import os
import sys
import unittest
from datetime import date
from pathlib import Path

os.environ["APP_MODE"] = "demo"
os.environ["LLM_PROVIDER"] = "mock"
os.environ.pop("ENABLE_EVIDENCE_SEARCH", None)
os.environ["SQLITE_DB_PATH"] = "/tmp/commitlens_evidence_test.db"

db_path = Path(os.environ["SQLITE_DB_PATH"])
if db_path.exists():
    db_path.unlink()

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from decimal import Decimal

from fastapi import HTTPException

import evidence_search
import main
from evidence_search import _deterministic_outcome, _source_tier, build_query
from structures import CommitmentToVerify, WebVerifyRequest


class DeterministicOutcomeTests(unittest.TestCase):
    def test_met_and_missed_after_deadline(self):
        past = date(2025, 1, 1)
        self.assertEqual(
            _deterministic_outcome(">=", Decimal("45"), Decimal("45.9"), "2024-12-31", past),
            "met",
        )
        self.assertEqual(
            _deterministic_outcome(">=", Decimal("45"), Decimal("40"), "2024-12-31", past),
            "missed",
        )

    def test_on_track_and_behind_before_deadline(self):
        now = date(2026, 7, 18)
        self.assertEqual(
            _deterministic_outcome(">=", Decimal("45"), Decimal("45.9"), "2026-12-31", now),
            "on_track",
        )
        self.assertEqual(
            _deterministic_outcome(">=", Decimal("45"), Decimal("40"), "2026-12-31", now),
            "behind",
        )

    def test_missing_values_no_comparison(self):
        self.assertEqual(
            _deterministic_outcome(">=", None, Decimal("1"), "2024-12-31", date(2025, 1, 1)),
            "no_comparison",
        )

    def test_source_tier_and_query(self):
        self.assertEqual(_source_tier("https://www.reuters.com/x"), "authoritative")
        self.assertEqual(_source_tier("https://randomblog.example/x"), "other")
        self.assertIn("BlackRock", build_query("BlackRock", "operating_margin", "2026-12-31"))
        self.assertIn("2026", build_query("BlackRock", "operating_margin", "2026-12-31"))


class VerifyCommitmentLogicTests(unittest.TestCase):
    def test_verdict_from_stubbed_search_and_judge(self):
        # Stub web_search and the provider so the deterministic path is exercised
        # without any network or model.
        original_search = evidence_search.web_search
        evidence_search.web_search = lambda query, max_results=6: [
            {"title": "BlackRock Q2", "url": "https://finance.yahoo.com/x", "snippet": "margin 45.9%"}
        ]

        class _Provider:
            provider_name = "stub"
            model_name = "stub-1"

            def generate_structured(self, request):
                from datetime import UTC, datetime

                from llm_providers import LLMResponse

                return LLMResponse(
                    provider="stub",
                    model="stub-1",
                    timestamp=datetime.now(UTC),
                    execution_mode="local",
                    content={
                        "found": True,
                        "supports": "supports",
                        "reported_value": 45.9,
                        "unit": "%",
                        "period": "Q2 2026",
                        "quote": "adjusted operating margin was 45.9%",
                        "source_index": 0,
                    },
                    confidence=0.8,
                )

        try:
            finding = evidence_search.verify_commitment(
                company="BlackRock",
                statement="targeting 45% adjusted operating margin",
                metric_name="adjusted operating margin",
                target_operator=">=",
                target_value="45",
                metric_unit="%",
                deadline="2026-12-31",
                as_of_date="2026-07-18",
                provider=_Provider(),
            )
        finally:
            evidence_search.web_search = original_search

        self.assertEqual(finding["status"], "on_track")
        self.assertEqual(finding["reported_value"], "45.9")
        self.assertEqual(finding["source"]["tier"], "authoritative")


class VerifyWebEndpointGateTests(unittest.TestCase):
    def tearDown(self):
        os.environ.pop("ENABLE_EVIDENCE_SEARCH", None)

    def test_disabled_returns_403(self):
        os.environ.pop("ENABLE_EVIDENCE_SEARCH", None)
        request = WebVerifyRequest(
            company="BlackRock",
            commitments=[
                CommitmentToVerify(
                    id="c1",
                    statement_text="x",
                    metric_name="m",
                    target_operator=">=",
                    target_value="1",
                )
            ],
        )
        with self.assertRaises(HTTPException) as ctx:
            main.verify_commitments_web(request)
        self.assertEqual(ctx.exception.status_code, 403)


if __name__ == "__main__":
    unittest.main()
