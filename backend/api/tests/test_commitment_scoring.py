import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from commitment_scoring import (
    CommitmentScoreInput,
    calculate_commitment_reliability_score,
    normalize_commitment_status,
)


class CommitmentReliabilityScoreTests(unittest.TestCase):
    def test_no_score_for_empty_input_protects_division_by_zero(self):
        score = calculate_commitment_reliability_score([])

        self.assertIsNone(score.commitmentReliabilityScore)
        self.assertTrue(score.insufficientEvidence)
        self.assertEqual(score.sampleSize, 0)
        self.assertEqual(score.confidenceBand, "none")

    def test_pending_and_unverifiable_are_not_failures(self):
        score = calculate_commitment_reliability_score(
            [
                CommitmentScoreInput(status="fulfilled", deadline_adherence=1, evidence_completeness=1, source_quality=1),
                CommitmentScoreInput(status="pending"),
                CommitmentScoreInput(status="unverifiable"),
            ]
        )

        self.assertIsNone(score.commitmentReliabilityScore)
        self.assertEqual(score.sampleSize, 1)
        self.assertIn("Pending and unverifiable", score.explanations[0])

    def test_minimum_sample_size_allows_score_once_enough_evidence_exists(self):
        score = calculate_commitment_reliability_score(
            [
                CommitmentScoreInput(status="fulfilled", deadline_adherence=1, evidence_completeness=0.9, source_quality=0.9),
                CommitmentScoreInput(status="partially_fulfilled", deadline_adherence=0.5, evidence_completeness=0.8, source_quality=0.8),
                CommitmentScoreInput(status="contradicted", deadline_adherence=0, evidence_completeness=0.8, source_quality=0.8),
            ]
        )

        self.assertIsNotNone(score.commitmentReliabilityScore)
        self.assertFalse(score.insufficientEvidence)
        self.assertEqual(score.sampleSize, 3)
        self.assertEqual(score.componentBreakdown["completionRate"], 0.3333)
        self.assertEqual(score.componentBreakdown["partialFulfillmentRate"], 0.3333)
        self.assertEqual(score.componentBreakdown["contradictionRate"], 0.3333)
        self.assertGreaterEqual(len(score.explanations), 8)

    def test_ambiguous_commitment_reduces_supported_clarity_score(self):
        score = calculate_commitment_reliability_score(
            [
                CommitmentScoreInput(status="fulfilled", deadline_adherence=1, evidence_completeness=1, source_quality=1),
                CommitmentScoreInput(status="fulfilled", deadline_adherence=1, evidence_completeness=1, source_quality=1),
                CommitmentScoreInput(status="ambiguous", deadline_adherence=0.25, evidence_completeness=0.3, source_quality=0.7),
            ]
        )

        self.assertEqual(score.componentBreakdown["supportedClarityScore"], 0.6667)
        self.assertIn("Unsupported or ambiguous adjustment", score.explanations[-1])

    def test_legacy_statuses_normalize_without_person_character_labels(self):
        self.assertEqual(normalize_commitment_status("true"), "fulfilled")
        self.assertEqual(normalize_commitment_status("false"), "contradicted")
        self.assertEqual(normalize_commitment_status("future"), "pending")
        self.assertEqual(normalize_commitment_status(None), "unverifiable")


if __name__ == "__main__":
    unittest.main()
