import os
import sys
import unittest
from datetime import UTC, date
from pathlib import Path

os.environ["APP_MODE"] = "demo"
os.environ["LLM_PROVIDER"] = "mock"
os.environ["SQLITE_DB_PATH"] = "/tmp/commitlens_transcript_intake_test.db"

db_path = Path(os.environ["SQLITE_DB_PATH"])
if db_path.exists():
    db_path.unlink()

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import HTTPException

from commitment_extraction import (
    LLMExtractionError,
    build_transcript_case,
    extract_commitment_hints,
    extract_commitment_hints_llm,
    split_transcript_into_passages,
)
from database import engine, initialize_database
from llm_providers import LLMResponse
from main import extract_commitments_preview, run_workflow_from_transcript
from structures import TranscriptIntakeRequest


class _StubProvider:
    """A deterministic stand-in for an LLM provider (no Ollama needed in tests)."""

    provider_name = "stub"
    model_name = "stub-1"

    def __init__(self, content=None, error=None):
        self._content = content or {"commitments": []}
        self._error = error

    def generate_structured(self, request):
        from datetime import datetime

        return LLMResponse(
            provider=self.provider_name,
            model=self.model_name,
            timestamp=datetime.now(UTC),
            execution_mode="local",
            content=self._content if not self._error else {"error": self._error},
            confidence=0.8,
            error=self._error,
        )

TRANSCRIPT = """
Marcus Reed: We expect revenue to grow at least 20% by the end of fiscal 2026.
Lena Ortiz: We aim to reduce net debt to below $500 million by Q4 2026. We value our team.
Priya Shah: We plan to open 150 new stores by 2026.
"""


class TranscriptExtractionTests(unittest.TestCase):
    def test_splits_speaker_turns(self):
        passages = split_transcript_into_passages(TRANSCRIPT, default_speaker="CEO")
        speakers = {p["speaker_name"] for p in passages}
        self.assertIn("Marcus Reed", speakers)
        self.assertIn("Priya Shah", speakers)

    def test_extracts_measurable_commitments(self):
        passages = split_transcript_into_passages(TRANSCRIPT, default_speaker="CEO")
        hints = extract_commitment_hints(passages, reference_date=date(2025, 2, 1))
        measurable = [h for h in hints if h["measurable"]]
        self.assertEqual(len(measurable), 3)

        by_metric = {h["metric_name"]: h for h in measurable}
        self.assertEqual(by_metric["revenue"]["target_operator"], ">=")
        self.assertEqual(by_metric["revenue"]["target_value"], "20")
        self.assertEqual(by_metric["revenue"]["metric_unit"], "%")
        self.assertEqual(by_metric["revenue"]["deadline"], "2026-12-31")
        self.assertEqual(by_metric["net_debt"]["target_operator"], "<=")
        self.assertEqual(by_metric["net_debt"]["target_value"], "500000000")

    def test_flags_survey_statements_as_market_signals(self):
        # A survey/third-party statement ("respondents intend ...") is kept but flagged
        # as a market signal so the UI shows it apart from the issuer's own commitments.
        survey = (
            "Armando Senra: Nearly one-third (32%) of family offices intend to increase "
            "their allocations to private credit by 2026. Over the following year, "
            "respondents intend to increase infrastructure allocations to 54%."
        )
        passages = split_transcript_into_passages(survey, default_speaker="CEO")
        hints = extract_commitment_hints(passages, reference_date=date(2025, 2, 1))
        self.assertTrue(hints)
        self.assertTrue(all(h["is_market_signal"] for h in hints))

        # A first-person company commitment is NOT a market signal.
        own = split_transcript_into_passages(
            "Armando Senra: We expect revenue to grow at least 20% by fiscal 2026.",
            default_speaker="CEO",
        )
        own_hints = extract_commitment_hints(own, reference_date=date(2025, 2, 1))
        self.assertTrue(own_hints)
        self.assertFalse(any(h["is_market_signal"] for h in own_hints))

    def test_ignores_non_commitment_sentences(self):
        passages = split_transcript_into_passages(
            "Lena Ortiz: We value our team and culture very much.",
            default_speaker="CEO",
        )
        hints = extract_commitment_hints(passages, reference_date=date(2025, 2, 1))
        self.assertEqual(hints, [])

    def test_llm_path_uses_number_fallback_and_deterministic_dates(self):
        # The LLM returns worded numbers the rule parser cannot digit-parse; the
        # transcribed number is used as a fallback, dates stay deterministic.
        content = {
            "commitments": [
                {
                    "passage_id": "passage_1",
                    "executive_name": "Lena Ortiz",
                    "statement": "We will bring net debt below half a billion dollars by Q4 2026.",
                    "metric_name": "net_debt",
                    "metric_unit": "USD",
                    "direction": "decrease",
                    "target_value_text": "half a billion dollars",
                    "target_value_number": 500000000,
                    "deadline_text": "Q4 2026",
                }
            ]
        }
        passages = split_transcript_into_passages(
            "Lena Ortiz: We will bring net debt below half a billion dollars by Q4 2026.",
            default_speaker="CEO",
        )
        hints = extract_commitment_hints_llm(
            passages, reference_date=date(2025, 2, 1), provider=_StubProvider(content)
        )
        self.assertEqual(len(hints), 1)
        self.assertTrue(hints[0]["measurable"])
        self.assertEqual(hints[0]["target_value"], "500000000")
        self.assertEqual(hints[0]["target_operator"], "<=")
        self.assertEqual(hints[0]["deadline"], "2026-12-31")

    def test_llm_invented_deadline_year_is_rejected(self):
        # The statement has NO timeframe; the model hallucinates "by 2026" into
        # deadline_text. The deadline must stay unset (not stated) rather than become a
        # fabricated 2026-12-31 date (regression: BlackRock 2025 chairman's letter).
        content = {
            "commitments": [
                {
                    "passage_id": "passage_1",
                    "executive_name": "Larry Fink",
                    "statement": "We expect our alternatives platform to reach $600 billion in client assets.",
                    "metric_name": "client_assets",
                    "metric_unit": "USD",
                    "direction": "increase",
                    "target_value_text": "$600 billion",
                    "target_value_number": 600000000000,
                    "deadline_text": "by 2026",
                    "is_forward_looking": True,
                }
            ]
        }
        passages = split_transcript_into_passages(
            "Larry Fink: We expect our alternatives platform to reach $600 billion in client assets.",
            default_speaker="CEO",
        )
        hints = extract_commitment_hints_llm(
            passages, reference_date=date(2026, 1, 1), provider=_StubProvider(content)
        )
        self.assertEqual(len(hints), 1)
        self.assertTrue(hints[0]["measurable"])
        self.assertIsNone(hints[0]["deadline"])

    def test_llm_provider_error_raises(self):
        passages = split_transcript_into_passages("Ana Lee: We plan things.", "CEO")
        with self.assertRaises(LLMExtractionError):
            extract_commitment_hints_llm(
                passages,
                reference_date=date(2025, 2, 1),
                provider=_StubProvider(error="ollama down"),
            )

    def test_build_case_includes_as_of_date_and_hints(self):
        case = build_transcript_case(
            transcript=TRANSCRIPT,
            company="Northwind Retail",
            executive="Lena Ortiz",
            publication_date="2025-02-01",
            as_of_date="2026-07-18",
        )
        self.assertEqual(case["as_of_date"], "2026-07-18")
        self.assertEqual(case["source_document"]["issuer_id"], "northwind_retail")
        self.assertEqual(len([h for h in case["commitment_hints"] if h["measurable"]]), 3)


class TranscriptIntakeEndpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        initialize_database()

    @classmethod
    def tearDownClass(cls):
        engine.dispose()
        if db_path.exists():
            db_path.unlink()

    def _request(self, **overrides):
        defaults = {
            "transcript": TRANSCRIPT,
            "company": "Northwind Retail",
            "executive": "Lena Ortiz",
            "publication_date": "2025-02-01",
            "as_of_date": "2026-07-18",
        }
        defaults.update(overrides)
        return TranscriptIntakeRequest(**defaults)

    def test_preview_reports_measurable_count(self):
        result = extract_commitments_preview(self._request())
        self.assertEqual(result["measurable_count"], 3)
        self.assertFalse(result["external_calls_made"])
        self.assertEqual(result["extraction_engine"], "deterministic_parser")

    def test_full_run_completes_with_pending_no_evidence(self):
        # The endpoint returns a demo-shaped payload so it drives the same dashboard.
        result = run_workflow_from_transcript(self._request())
        workflow = result["workflow_result"]
        self.assertEqual(workflow.state.status, "completed")
        self.assertEqual(len(workflow.commitments), 3)
        # No evidence supplied and deadlines are in the future -> pending.
        statuses = {v.status for v in workflow.verification_results}
        self.assertEqual(statuses, {"pending"})
        self.assertIsNotNone(result["final_report"])
        self.assertEqual(result["extraction_engine"], "deterministic_parser")
        self.assertIsNone(result["llm_error"])
        self.assertEqual(result["actual_status_counts"]["pending"], 3)
        self.assertEqual(result["company"], "Northwind Retail")

    def test_no_commitments_returns_422(self):
        with self.assertRaises(HTTPException) as ctx:
            run_workflow_from_transcript(
                self._request(transcript="Lena Ortiz: We love our customers.")
            )
        self.assertEqual(ctx.exception.status_code, 422)

    def test_invalid_publication_date_returns_422(self):
        with self.assertRaises(HTTPException) as ctx:
            extract_commitments_preview(self._request(publication_date="not-a-date"))
        self.assertEqual(ctx.exception.status_code, 422)


if __name__ == "__main__":
    unittest.main()
