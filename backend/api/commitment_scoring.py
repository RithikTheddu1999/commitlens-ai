"""Deterministic Commitment Reliability Score utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

CommitmentOutcomeStatus = Literal[
    "fulfilled",
    "partially_fulfilled",
    "contradicted",
    "pending",
    "ambiguous",
    "unverifiable",
]

MIN_SCORABLE_COMMITMENTS = 3


@dataclass(frozen=True)
class CommitmentScoreInput:
    status: CommitmentOutcomeStatus
    deadline_adherence: float | None = None
    evidence_completeness: float | None = None
    source_quality: float | None = None
    material_revision_count: int = 0
    unsupported_or_ambiguous: bool = False


@dataclass(frozen=True)
class CommitmentReliabilityScore:
    commitmentReliabilityScore: float | None
    confidenceBand: Literal["none", "low", "medium", "high"]
    sampleSize: int
    minimumSampleSize: int
    insufficientEvidence: bool
    formulaVersion: str
    componentBreakdown: dict[str, float | int | None]
    explanations: list[str]


def normalize_commitment_status(value: str | None) -> CommitmentOutcomeStatus:
    normalized = (value or "").strip().lower()
    legacy_map: dict[str, CommitmentOutcomeStatus] = {
        "true": "fulfilled",
        "false": "contradicted",
        "future": "pending",
        "unverified": "unverifiable",
        "": "unverifiable",
    }
    if normalized in legacy_map:
        return legacy_map[normalized]
    if normalized in {
        "fulfilled",
        "partially_fulfilled",
        "contradicted",
        "pending",
        "ambiguous",
        "unverifiable",
    }:
        return normalized  # type: ignore[return-value]
    return "unverifiable"


def _bounded(value: float | None, default: float) -> float:
    if value is None:
        return default
    return max(0.0, min(1.0, float(value)))


def _confidence_band(sample_size: int, evidence_completeness: float, source_quality: float) -> Literal["none", "low", "medium", "high"]:
    if sample_size < MIN_SCORABLE_COMMITMENTS:
        return "none"
    if sample_size >= 10 and evidence_completeness >= 0.8 and source_quality >= 0.8:
        return "high"
    if sample_size >= 5 and evidence_completeness >= 0.65 and source_quality >= 0.65:
        return "medium"
    return "low"


def calculate_commitment_reliability_score(
    items: list[CommitmentScoreInput],
    *,
    minimum_sample_size: int = MIN_SCORABLE_COMMITMENTS,
) -> CommitmentReliabilityScore:
    """Calculate an aggregate score from measurable, evidence-backed commitments.

    Formula version `commitlens_crs_aggregate_v1`:

    score =
      completion_rate * 0.30
      + partial_rate * 0.15
      + non_contradiction_rate * 0.20
      + avg_deadline_adherence * 0.10
      + avg_evidence_completeness * 0.10
      + avg_source_quality * 0.10
      + revision_score * 0.03
      + supported_clarity_score * 0.02

    Pending and unverifiable commitments are excluded from the scorable denominator
    because they should not be treated as failures. Ambiguous commitments are
    counted only in the unsupported/ambiguous component.
    """

    scorable_statuses = {"fulfilled", "partially_fulfilled", "contradicted", "ambiguous"}
    scorable = [item for item in items if item.status in scorable_statuses]
    sample_size = len(scorable)
    explanations: list[str] = [
        "Pending and unverifiable commitments are excluded from failure-rate calculations.",
    ]

    if sample_size < minimum_sample_size:
        return CommitmentReliabilityScore(
            commitmentReliabilityScore=None,
            confidenceBand="none",
            sampleSize=sample_size,
            minimumSampleSize=minimum_sample_size,
            insufficientEvidence=True,
            formulaVersion="commitlens_crs_aggregate_v1",
            componentBreakdown={
                "completionRate": None,
                "partialFulfillmentRate": None,
                "contradictionRate": None,
                "nonContradictionRate": None,
                "deadlineAdherence": None,
                "evidenceCompleteness": None,
                "sourceQuality": None,
                "revisionScore": None,
                "supportedClarityScore": None,
            },
            explanations=[
                *explanations,
                f"No score: {sample_size} scorable commitments is below the minimum sample size of {minimum_sample_size}.",
            ],
        )

    denominator = float(sample_size)
    fulfilled_count = sum(1 for item in scorable if item.status == "fulfilled")
    partial_count = sum(1 for item in scorable if item.status == "partially_fulfilled")
    contradicted_count = sum(1 for item in scorable if item.status == "contradicted")
    unsupported_count = sum(
        1
        for item in scorable
        if item.status == "ambiguous" or item.unsupported_or_ambiguous
    )
    revision_count = sum(max(0, item.material_revision_count) for item in scorable)

    completion_rate = fulfilled_count / denominator
    partial_rate = partial_count / denominator
    contradiction_rate = contradicted_count / denominator
    non_contradiction_rate = 1.0 - contradiction_rate
    deadline_adherence = sum(_bounded(item.deadline_adherence, 0.5) for item in scorable) / denominator
    evidence_completeness = sum(_bounded(item.evidence_completeness, 0.0) for item in scorable) / denominator
    source_quality = sum(_bounded(item.source_quality, 0.0) for item in scorable) / denominator
    revision_score = max(0.0, 1.0 - (revision_count / denominator))
    supported_clarity_score = max(0.0, 1.0 - (unsupported_count / denominator))

    score = (
        completion_rate * 0.30
        + partial_rate * 0.15
        + non_contradiction_rate * 0.20
        + deadline_adherence * 0.10
        + evidence_completeness * 0.10
        + source_quality * 0.10
        + revision_score * 0.03
        + supported_clarity_score * 0.02
    )

    explanations.extend(
        [
            f"Completion contribution changed with {fulfilled_count} fulfilled of {sample_size} scorable commitments.",
            f"Partial-fulfillment contribution changed with {partial_count} partially fulfilled commitments.",
            f"Contradiction penalty changed with {contradicted_count} contradicted commitments.",
            f"Deadline adherence average is {deadline_adherence:.4f}.",
            f"Evidence completeness average is {evidence_completeness:.4f}.",
            f"Source quality average is {source_quality:.4f}.",
            f"Material revision adjustment used {revision_count} revision(s).",
            f"Unsupported or ambiguous adjustment used {unsupported_count} commitment(s).",
        ]
    )

    return CommitmentReliabilityScore(
        commitmentReliabilityScore=round(score, 4),
        confidenceBand=_confidence_band(sample_size, evidence_completeness, source_quality),
        sampleSize=sample_size,
        minimumSampleSize=minimum_sample_size,
        insufficientEvidence=False,
        formulaVersion="commitlens_crs_aggregate_v1",
        componentBreakdown={
            "completionRate": round(completion_rate, 4),
            "partialFulfillmentRate": round(partial_rate, 4),
            "contradictionRate": round(contradiction_rate, 4),
            "nonContradictionRate": round(non_contradiction_rate, 4),
            "deadlineAdherence": round(deadline_adherence, 4),
            "evidenceCompleteness": round(evidence_completeness, 4),
            "sourceQuality": round(source_quality, 4),
            "revisionScore": round(revision_score, 4),
            "supportedClarityScore": round(supported_clarity_score, 4),
        },
        explanations=explanations,
    )

