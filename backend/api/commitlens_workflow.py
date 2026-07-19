"""Small deterministic CommitLens AI multi-agent workflow.

The workflow is intentionally explicit for demo and interview use. Agents are
plain Python classes coordinated by a lightweight runner; deterministic tools
handle dates, numeric comparisons, scoring, and review routing.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable
from datetime import UTC, date, datetime
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from runtime_config import DISABLED_IN_DEMO, get_app_mode, get_llm_provider

WorkflowStatus = Literal["queued", "running", "blocked", "completed", "failed"]
CommitmentStatus = Literal[
    "new",
    "needs_evidence",
    "pending",
    "fulfilled",
    "partially_fulfilled",
    "contradicted",
    "ambiguous",
    "unverifiable",
]
FinalStatus = Literal[
    "fulfilled",
    "partially_fulfilled",
    "contradicted",
    "pending",
    "ambiguous",
    "unverifiable",
]
RiskLevel = Literal["low", "medium", "high", "critical"]


SOURCE_QUALITY = {
    "regulator": 0.98,
    "audited": 0.95,
    "issuer": 0.85,
    "reputable_media": 0.72,
    "third_party": 0.6,
    "unknown": 0.4,
}

RETRY_LIMITS = {
    "intake": 0,
    "commitment_extraction": 1,
    "evidence_research": 0,
    "verification": 0,
    "financial_risk": 0,
    "governance_review": 0,
}


class WorkflowError(RuntimeError):
    pass


class WorkflowBlocked(RuntimeError):
    pass


# Shared literal domains for audit events and deterministic checks. Defining these
# once keeps the dataclass fields and the helper method signatures type-consistent.
EntityType = Literal[
    "workflow",
    "source_document",
    "commitment",
    "evidence",
    "verification",
    "risk",
    "review",
    "report",
]
CheckType = Literal[
    "date",
    "numeric",
    "source_quality",
    "completeness",
    "contradiction",
    "risk",
    "review",
    "score",
]


class AuditEvent(BaseModel):
    id: str
    run_id: str
    entity_type: EntityType
    entity_id: str | None = None
    agent_name: str
    action: str
    status: Literal["started", "completed", "skipped", "failed", "blocked"]
    input_refs: list[str] = Field(default_factory=list)
    output_refs: list[str] = Field(default_factory=list)
    disabled_components: list[str] = Field(default_factory=list)
    mocked_components: list[str] = Field(default_factory=list)
    message: str
    error_type: str | None = None
    error_detail: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ToolCallLog(BaseModel):
    id: str
    run_id: str
    agent_name: str
    tool_name: str
    input_refs: list[str] = Field(default_factory=list)
    inputs: dict[str, Any] = Field(default_factory=dict)
    output: dict[str, Any] = Field(default_factory=dict)
    status: Literal["completed", "failed"]
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class WorkflowState(BaseModel):
    run_id: str
    case_id: str
    app_mode: Literal["demo", "local", "external"]
    llm_provider: Literal["mock", "ollama", "groq"]
    issuer_id: str | None = None
    source_document_ids: list[str] = Field(default_factory=list)
    passage_ids: list[str] = Field(default_factory=list)
    commitment_ids: list[str] = Field(default_factory=list)
    evidence_source_ids: list[str] = Field(default_factory=list)
    verification_result_ids: list[str] = Field(default_factory=list)
    risk_assessment_ids: list[str] = Field(default_factory=list)
    review_task_ids: list[str] = Field(default_factory=list)
    disabled_components: list[str] = Field(default_factory=list)
    mocked_components: list[str] = Field(default_factory=list)
    retry_counts: dict[str, int] = Field(default_factory=dict)
    current_step: str = "queued"
    status: WorkflowStatus = "queued"
    errors: list[str] = Field(default_factory=list)
    human_review_required: bool = False
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class SourceDocument(BaseModel):
    id: str
    issuer_id: str
    company: str
    ticker: str | None = None
    executive: str
    executive_title: str | None = None
    source_type: str
    title: str
    publication_date: date
    publisher: str
    source_quality_tier: str
    is_demo_data: bool = False


class SourcePassage(BaseModel):
    id: str
    source_document_id: str
    sequence: int
    speaker_name: str
    text: str


class CommitmentCandidate(BaseModel):
    id: str
    source_document_id: str
    passage_id: str
    issuer_id: str
    executive_name: str
    statement_text: str
    normalized_commitment: str
    metric_name: str | None = None
    metric_unit: str | None = None
    target_operator: Literal[">=", ">", "<=", "<", "=", "range", "complete_by", "unknown"]
    target_value: Decimal | None = None
    baseline_value: Decimal | None = None
    deadline: date | None = None
    deadline_type: Literal["explicit", "inferred", "none"]
    scope: str | None = None
    measurable: bool
    partial_credit_allowed: bool = False
    non_measurable_reason: str | None = None
    extraction_confidence: float
    is_market_signal: bool = False
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class Commitment(BaseModel):
    id: str
    candidate_id: str
    issuer_id: str
    executive_name: str
    statement_text: str
    normalized_commitment: str
    metric_name: str
    metric_unit: str
    target_operator: Literal[">=", ">", "<=", "<", "=", "range", "complete_by", "unknown"]
    target_value: Decimal | None = None
    baseline_value: Decimal | None = None
    deadline: date | None = None
    deadline_type: Literal["explicit", "inferred", "none"]
    scope: str | None = None
    partial_credit_allowed: bool = False
    measurable: bool = True
    is_market_signal: bool = False
    status: CommitmentStatus = "needs_evidence"
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class EvidenceRecord(BaseModel):
    id: str
    title: str
    evidence_type: str
    publisher: str
    source_quality_tier: str
    publication_date: date
    metric_name: str
    value: Decimal | None = None
    unit: str | None = None
    evidence_date: date
    actual_completion_date: date | None = None
    finding_text: str
    local_path: str
    risk_categories: list[str] = Field(default_factory=list)
    is_demo_data: bool = False


class EvidenceFinding(BaseModel):
    id: str
    commitment_id: str
    evidence_source_id: str
    finding_text: str
    extracted_metric_name: str
    extracted_value: Decimal | None = None
    extracted_unit: str | None = None
    evidence_date: date
    source_quality_score: float
    relevance_confidence: float
    rank_score: float
    citation: str
    supports_status: FinalStatus


class EvidenceLineage(BaseModel):
    commitment_id: str
    evidence_finding_ids: list[str]
    evidence_source_ids: list[str]
    citations: list[str]


class DeterministicCheck(BaseModel):
    id: str
    commitment_id: str
    check_type: CheckType
    inputs: dict[str, Any]
    output: dict[str, Any]
    passed: bool
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ScoreBreakdown(BaseModel):
    outcome_match_score: float
    source_quality_score: float
    deadline_adherence_score: float
    contradiction_score: float
    evidence_completeness_score: float
    reliability_score: float
    formula_version: str = "commitlens_crs_v1"


class VerificationResult(BaseModel):
    id: str
    commitment_id: str
    status: FinalStatus
    confidence: float
    score_breakdown: ScoreBreakdown
    rationale: str
    evidence_finding_ids: list[str]
    deterministic_check_ids: list[str]
    requires_human_review: bool
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class RiskAssessment(BaseModel):
    id: str
    commitment_id: str
    verification_result_id: str
    risk_level: RiskLevel
    risk_categories: list[str]
    exposure_estimate: Decimal | None = None
    exposure_unit: str | None = None
    rationale: str
    deterministic_check_ids: list[str]
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ReviewDecision(BaseModel):
    id: str
    commitment_id: str
    verification_result_id: str
    requires_human_review: bool
    review_state: Literal["not_required", "queued"]
    reasons: list[str]
    approved: bool = False
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class CommitmentReportEntry(BaseModel):
    commitment_id: str
    statement: str
    status: FinalStatus
    reliability_score: float
    evidence_citations: list[str]
    risk_level: RiskLevel
    human_review_required: bool
    rationale: str


class ResearchReport(BaseModel):
    id: str
    run_id: str
    title: str
    executive_summary: str
    commitment_results: list[CommitmentReportEntry]
    disabled_components: list[str]
    mocked_components: list[str]
    audit_event_count: int
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class WorkflowRunResult(BaseModel):
    state: WorkflowState
    source_document: SourceDocument | None = None
    passages: list[SourcePassage] = Field(default_factory=list)
    candidates: list[CommitmentCandidate] = Field(default_factory=list)
    commitments: list[Commitment] = Field(default_factory=list)
    evidence_repository: list[EvidenceRecord] = Field(default_factory=list)
    evidence_findings: list[EvidenceFinding] = Field(default_factory=list)
    verification_results: list[VerificationResult] = Field(default_factory=list)
    risk_assessments: list[RiskAssessment] = Field(default_factory=list)
    review_decisions: list[ReviewDecision] = Field(default_factory=list)
    deterministic_checks: list[DeterministicCheck] = Field(default_factory=list)
    audit_events: list[AuditEvent] = Field(default_factory=list)
    tool_calls: list[ToolCallLog] = Field(default_factory=list)
    evidence_lineage: list[EvidenceLineage] = Field(default_factory=list)
    report: ResearchReport | None = None


class WorkflowContext:
    def __init__(
        self,
        case_id: str,
        event_sink: Callable[[AuditEvent], None] | None = None,
    ):
        app_mode = get_app_mode()
        self.state = WorkflowState(
            run_id=f"run_{uuid.uuid4().hex[:12]}",
            case_id=case_id,
            app_mode=app_mode,  # type: ignore[arg-type]
            llm_provider=get_llm_provider(),  # type: ignore[arg-type]
            disabled_components=DISABLED_IN_DEMO[:] if app_mode == "demo" else [],
            mocked_components=["local_evidence_repository", "mock_model_provider"]
            if app_mode == "demo"
            else [],
        )
        self.source_document: SourceDocument | None = None
        self.passages: list[SourcePassage] = []
        self.candidates: list[CommitmentCandidate] = []
        self.commitments: list[Commitment] = []
        self.evidence_repository: list[EvidenceRecord] = []
        self.evidence_findings: list[EvidenceFinding] = []
        self.verification_results: list[VerificationResult] = []
        self.risk_assessments: list[RiskAssessment] = []
        self.review_decisions: list[ReviewDecision] = []
        self.deterministic_checks: list[DeterministicCheck] = []
        self.audit_events: list[AuditEvent] = []
        self.event_sink = event_sink
        self.tool_calls: list[ToolCallLog] = []
        self.evidence_lineage: list[EvidenceLineage] = []
        self.report: ResearchReport | None = None

    def touch(self, step: str, status: WorkflowStatus = "running") -> None:
        self.state.current_step = step
        self.state.status = status
        self.state.updated_at = datetime.now(UTC)

    def audit(
        self,
        *,
        agent_name: str,
        action: str,
        status: Literal["started", "completed", "skipped", "failed", "blocked"],
        entity_type: EntityType,
        entity_id: str | None = None,
        input_refs: list[str] | None = None,
        output_refs: list[str] | None = None,
        message: str,
        error: Exception | None = None,
    ) -> None:
        event = AuditEvent(
            id=f"audit_{uuid.uuid4().hex[:12]}",
            run_id=self.state.run_id,
            entity_type=entity_type,
            entity_id=entity_id,
            agent_name=agent_name,
            action=action,
            status=status,
            input_refs=input_refs or [],
            output_refs=output_refs or [],
            disabled_components=self.state.disabled_components,
            mocked_components=self.state.mocked_components,
            message=message,
            error_type=type(error).__name__ if error else None,
            error_detail=str(error) if error else None,
        )
        self.audit_events.append(event)
        if self.event_sink is not None:
            self.event_sink(event)

    def tool_call(
        self,
        *,
        agent_name: str,
        tool_name: str,
        inputs: dict[str, Any],
        output: dict[str, Any],
        input_refs: list[str] | None = None,
        status: Literal["completed", "failed"] = "completed",
    ) -> None:
        self.tool_calls.append(
            ToolCallLog(
                id=f"tool_{uuid.uuid4().hex[:12]}",
                run_id=self.state.run_id,
                agent_name=agent_name,
                tool_name=tool_name,
                input_refs=input_refs or [],
                inputs=inputs,
                output=output,
                status=status,
            )
        )

    def check(
        self,
        *,
        commitment_id: str,
        check_type: CheckType,
        inputs: dict[str, Any],
        output: dict[str, Any],
        passed: bool,
    ) -> DeterministicCheck:
        check = DeterministicCheck(
            id=f"check_{uuid.uuid4().hex[:12]}",
            commitment_id=commitment_id,
            check_type=check_type,
            inputs=inputs,
            output=output,
            passed=passed,
        )
        self.deterministic_checks.append(check)
        return check

    def result(self) -> WorkflowRunResult:
        return WorkflowRunResult(
            state=self.state,
            source_document=self.source_document,
            passages=self.passages,
            candidates=self.candidates,
            commitments=self.commitments,
            evidence_repository=self.evidence_repository,
            evidence_findings=self.evidence_findings,
            verification_results=self.verification_results,
            risk_assessments=self.risk_assessments,
            review_decisions=self.review_decisions,
            deterministic_checks=self.deterministic_checks,
            audit_events=self.audit_events,
            tool_calls=self.tool_calls,
            evidence_lineage=self.evidence_lineage,
            report=self.report,
        )


def parse_date(value: str) -> date:
    return date.fromisoformat(value)


def parse_decimal(value: Any) -> Decimal | None:
    if value is None:
        return None
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise WorkflowError(f"Invalid decimal value: {value!r}") from exc


def compare_deadline(deadline: date, observed_date: date) -> dict[str, Any]:
    if observed_date <= deadline:
        relation = "on_or_before_deadline"
        passed = True
    else:
        relation = "after_deadline"
        passed = False
    return {
        "deadline": deadline.isoformat(),
        "observed_date": observed_date.isoformat(),
        "relation": relation,
        "passed": passed,
        "days_delta": (observed_date - deadline).days,
    }


def compare_numeric_outcome(
    *,
    operator: str,
    target_value: Decimal,
    actual_value: Decimal,
) -> dict[str, Any]:
    comparisons = {
        ">=": actual_value >= target_value,
        ">": actual_value > target_value,
        "<=": actual_value <= target_value,
        "<": actual_value < target_value,
        "=": actual_value == target_value,
    }
    if operator not in comparisons:
        raise WorkflowError(f"Unsupported numeric operator: {operator}")
    ratio = Decimal("0") if target_value == 0 else actual_value / target_value
    return {
        "operator": operator,
        "target_value": str(target_value),
        "actual_value": str(actual_value),
        "passed": comparisons[operator],
        "actual_to_target_ratio": str(ratio.quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)),
    }


def rank_source_quality(source_quality_tier: str) -> float:
    return SOURCE_QUALITY.get(source_quality_tier, SOURCE_QUALITY["unknown"])


def calculate_reliability_score(
    *,
    outcome_match_score: float,
    source_quality_score: float,
    deadline_adherence_score: float,
    contradiction_score: float,
    evidence_completeness_score: float,
) -> ScoreBreakdown:
    score = (
        outcome_match_score * 0.35
        + source_quality_score * 0.20
        + deadline_adherence_score * 0.20
        + contradiction_score * 0.15
        + evidence_completeness_score * 0.10
    )
    return ScoreBreakdown(
        outcome_match_score=round(outcome_match_score, 4),
        source_quality_score=round(source_quality_score, 4),
        deadline_adherence_score=round(deadline_adherence_score, 4),
        contradiction_score=round(contradiction_score, 4),
        evidence_completeness_score=round(evidence_completeness_score, 4),
        reliability_score=round(score, 4),
    )


def _model_to_dict(model: BaseModel) -> dict[str, Any]:
    if hasattr(model, "model_dump"):
        return model.model_dump()
    return model.dict()


def _load_demo_case(case_id: str) -> dict[str, Any]:
    fixture_paths = {
        "demo-democorp-q2-2026": Path(__file__).parent
        / "demo_fixtures"
        / "commitlens_demo_case.json",
        "asteria-complete-demo": Path(__file__).parent
        / "demo_fixtures"
        / "asteria_commerce_group"
        / "company_profile.json",
    }
    path = fixture_paths.get(case_id)
    if path is None:
        raise WorkflowError(f"Unknown local demo case: {case_id}")
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


class BaseAgent:
    name = "Base Agent"
    step = "base"

    def run(self, ctx: WorkflowContext, case: dict[str, Any]) -> None:
        raise NotImplementedError

    def run_with_retries(self, ctx: WorkflowContext, case: dict[str, Any]) -> None:
        limit = RETRY_LIMITS[self.step]
        for attempt in range(limit + 1):
            ctx.state.retry_counts[self.step] = attempt
            ctx.touch(self.step)
            ctx.audit(
                agent_name=self.name,
                action="run",
                status="started",
                entity_type="workflow",
                message=f"{self.name} started attempt {attempt + 1}.",
            )
            try:
                self.run(ctx, case)
                ctx.audit(
                    agent_name=self.name,
                    action="run",
                    status="completed",
                    entity_type="workflow",
                    message=f"{self.name} completed.",
                )
                return
            except WorkflowBlocked as exc:
                ctx.state.status = "blocked"
                ctx.state.errors.append(str(exc))
                ctx.audit(
                    agent_name=self.name,
                    action="run",
                    status="blocked",
                    entity_type="workflow",
                    message=str(exc),
                    error=exc,
                )
                raise
            except Exception as exc:
                if attempt >= limit:
                    ctx.state.status = "failed"
                    ctx.state.errors.append(str(exc))
                    ctx.audit(
                        agent_name=self.name,
                        action="run",
                        status="failed",
                        entity_type="workflow",
                        message=f"{self.name} failed after {attempt + 1} attempt(s).",
                        error=exc,
                    )
                    raise


class IntakeAgent(BaseAgent):
    name = "Intake Agent"
    step = "intake"

    def run(self, ctx: WorkflowContext, case: dict[str, Any]) -> None:
        source = case.get("source_document") or {}
        missing = [
            field
            for field in ("issuer_id", "company", "executive", "title", "publication_date")
            if not source.get(field)
        ]
        if missing:
            raise WorkflowBlocked(
                f"Intake blocked because required metadata is missing: {', '.join(missing)}"
            )

        document = SourceDocument(
            **{
                **source,
                "publication_date": parse_date(source["publication_date"]),
            }
        )
        passages = [
            SourcePassage(
                id=item["id"],
                source_document_id=item.get("source_document_id") or document.id,
                sequence=item["sequence"],
                speaker_name=item.get("speaker_name") or document.executive,
                text=item["text"],
            )
            for item in case.get("passages", [])
        ]
        if not passages:
            raise WorkflowBlocked("Intake blocked because the source has no passages.")

        ctx.source_document = document
        ctx.passages = passages
        ctx.state.issuer_id = document.issuer_id
        source_document_ids = [
            item["id"] for item in case.get("source_documents", []) if item.get("id")
        ]
        ctx.state.source_document_ids = source_document_ids or [document.id]
        ctx.state.passage_ids = [passage.id for passage in passages]
        ctx.tool_call(
            agent_name=self.name,
            tool_name="parse_date",
            inputs={"publication_date": source["publication_date"]},
            output={"publication_date": document.publication_date.isoformat()},
            input_refs=[document.id],
        )
        ctx.audit(
            agent_name=self.name,
            action="validate_case",
            status="completed",
            entity_type="source_document",
            entity_id=document.id,
            output_refs=[document.id, *ctx.state.passage_ids],
            message="Validated issuer, executive, source title, publication date, and passages.",
        )


class CommitmentExtractionAgent(BaseAgent):
    name = "Commitment Extraction Agent"
    step = "commitment_extraction"

    def run(self, ctx: WorkflowContext, case: dict[str, Any]) -> None:
        if ctx.source_document is None:
            raise WorkflowError("Extraction requires an intake source document.")

        passage_ids = {passage.id for passage in ctx.passages}
        passage_source_documents = {
            passage.id: passage.source_document_id for passage in ctx.passages
        }
        for item in case.get("commitment_hints", []):
            if item["passage_id"] not in passage_ids:
                raise WorkflowError(f"Commitment hint references unknown passage {item['passage_id']}")
            candidate = CommitmentCandidate(
                **{
                    **item,
                    "source_document_id": passage_source_documents[item["passage_id"]],
                    "issuer_id": ctx.source_document.issuer_id,
                    "executive_name": item.get("speaker_name")
                    or next(
                        passage.speaker_name
                        for passage in ctx.passages
                        if passage.id == item["passage_id"]
                    ),
                    "target_value": parse_decimal(item.get("target_value")),
                    "baseline_value": parse_decimal(item.get("baseline_value")),
                    "deadline": parse_date(item["deadline"]) if item.get("deadline") else None,
                }
            )
            ctx.candidates.append(candidate)
            if not candidate.measurable:
                ctx.audit(
                    agent_name=self.name,
                    action="classify_candidate",
                    status="skipped",
                    entity_type="commitment",
                    entity_id=candidate.id,
                    input_refs=[candidate.passage_id],
                    message=(
                        "Candidate retained as non-measurable: "
                        f"{candidate.non_measurable_reason}"
                    ),
                )
                continue
            commitment = Commitment(
                id=f"commit_{candidate.id}",
                candidate_id=candidate.id,
                issuer_id=candidate.issuer_id,
                executive_name=candidate.executive_name,
                statement_text=candidate.statement_text,
                normalized_commitment=candidate.normalized_commitment,
                metric_name=candidate.metric_name or "unknown",
                metric_unit=candidate.metric_unit or "unknown",
                target_operator=candidate.target_operator,
                target_value=candidate.target_value,
                baseline_value=candidate.baseline_value,
                deadline=candidate.deadline,
                deadline_type=candidate.deadline_type,
                scope=candidate.scope,
                partial_credit_allowed=candidate.partial_credit_allowed,
                is_market_signal=candidate.is_market_signal,
            )
            ctx.commitments.append(commitment)
            ctx.audit(
                agent_name=self.name,
                action="extract_commitment",
                status="completed",
                entity_type="commitment",
                entity_id=commitment.id,
                input_refs=[candidate.passage_id],
                output_refs=[commitment.id],
                message=(
                    "Extracted measurable commitment with metric, target, deadline, "
                    "units, and qualifiers."
                ),
            )
        ctx.state.commitment_ids = [commitment.id for commitment in ctx.commitments]


class EvidenceResearchAgent(BaseAgent):
    name = "Evidence Research Agent"
    step = "evidence_research"

    def run(self, ctx: WorkflowContext, case: dict[str, Any]) -> None:
        records = [
            EvidenceRecord(
                **{
                    **item,
                    "publication_date": parse_date(item["publication_date"]),
                    "evidence_date": parse_date(item["evidence_date"]),
                    "actual_completion_date": parse_date(item["actual_completion_date"])
                    if item.get("actual_completion_date")
                    else None,
                    "value": parse_decimal(item.get("value")),
                }
            )
            for item in case.get("evidence_repository", [])
        ]
        ctx.evidence_repository = records

        for commitment in ctx.commitments:
            matches = [
                record
                for record in records
                if record.metric_name == commitment.metric_name
            ]
            for record in sorted(
                matches,
                key=lambda rec: (
                    rank_source_quality(rec.source_quality_tier),
                    rec.publication_date,
                ),
                reverse=True,
            ):
                quality = rank_source_quality(record.source_quality_tier)
                relevance = 1.0
                rank_score = round((quality * 0.4) + (relevance * 0.5) + 0.1, 4)
                finding = EvidenceFinding(
                    id=f"finding_{record.id}",
                    commitment_id=commitment.id,
                    evidence_source_id=record.id,
                    finding_text=record.finding_text,
                    extracted_metric_name=record.metric_name,
                    extracted_value=record.value,
                    extracted_unit=record.unit,
                    evidence_date=record.evidence_date,
                    source_quality_score=quality,
                    relevance_confidence=relevance,
                    rank_score=rank_score,
                    citation=f"{record.local_path}",
                    supports_status="unverifiable",
                )
                ctx.evidence_findings.append(finding)
                ctx.state.evidence_source_ids.append(record.id)
                ctx.tool_call(
                    agent_name=self.name,
                    tool_name="rank_source_quality",
                    inputs={"source_quality_tier": record.source_quality_tier},
                    output={
                        "source_quality_score": quality,
                        "relevance_confidence": relevance,
                        "rank_score": rank_score,
                    },
                    input_refs=[record.id, commitment.id],
                )
                ctx.audit(
                    agent_name=self.name,
                    action="search_local_evidence",
                    status="completed",
                    entity_type="evidence",
                    entity_id=finding.id,
                    input_refs=[commitment.id],
                    output_refs=[finding.id, record.id],
                    message="Matched commitment to exact local evidence record.",
                )


class VerificationAgent(BaseAgent):
    name = "Verification Agent"
    step = "verification"

    def run(self, ctx: WorkflowContext, case: dict[str, Any]) -> None:
        as_of_date = parse_date(case["as_of_date"])
        for commitment in ctx.commitments:
            findings = [
                finding
                for finding in ctx.evidence_findings
                if finding.commitment_id == commitment.id
            ]
            checks: list[DeterministicCheck] = []
            status: FinalStatus
            confidence = 0.0
            rationale = ""

            if commitment.deadline and commitment.deadline > as_of_date:
                status = "pending"
                confidence = 0.86
                output = {
                    "deadline": commitment.deadline.isoformat(),
                    "as_of_date": as_of_date.isoformat(),
                    "status": status,
                }
                checks.append(
                    ctx.check(
                        commitment_id=commitment.id,
                        check_type="date",
                        inputs={"deadline": commitment.deadline.isoformat(), "as_of_date": as_of_date.isoformat()},
                        output=output,
                        passed=True,
                    )
                )
                ctx.tool_call(
                    agent_name=self.name,
                    tool_name="compare_deadline",
                    inputs={"deadline": commitment.deadline.isoformat(), "as_of_date": as_of_date.isoformat()},
                    output=output,
                    input_refs=[commitment.id],
                )
                rationale = "Deadline has not passed as of the workflow date."
            elif not findings:
                status = "unverifiable"
                confidence = 0.4
                checks.append(
                    ctx.check(
                        commitment_id=commitment.id,
                        check_type="completeness",
                        inputs={"required_metric": commitment.metric_name},
                        output={"evidence_count": 0, "evidence_completeness_score": 0.0},
                        passed=False,
                    )
                )
                rationale = "No local evidence records matched the commitment metric."
            else:
                finding = findings[0]
                source_quality_check = ctx.check(
                    commitment_id=commitment.id,
                    check_type="source_quality",
                    inputs={"evidence_finding_id": finding.id},
                    output={"source_quality_score": finding.source_quality_score},
                    passed=finding.source_quality_score >= 0.6,
                )
                checks.append(source_quality_check)
                record = next(
                    record
                    for record in ctx.evidence_repository
                    if record.id == finding.evidence_source_id
                )
                if commitment.target_operator == "complete_by":
                    observed = record.actual_completion_date or finding.evidence_date
                    output = compare_deadline(commitment.deadline or finding.evidence_date, observed)
                    check = ctx.check(
                        commitment_id=commitment.id,
                        check_type="date",
                        inputs={
                            "deadline": (commitment.deadline or finding.evidence_date).isoformat(),
                            "observed_date": observed.isoformat(),
                        },
                        output=output,
                        passed=bool(output["passed"]),
                    )
                    checks.append(check)
                    ctx.tool_call(
                        agent_name=self.name,
                        tool_name="compare_deadline",
                        inputs=check.inputs,
                        output=output,
                        input_refs=[commitment.id, finding.id],
                    )
                    if output["passed"]:
                        status = "fulfilled"
                        confidence = 0.88
                        rationale = "Local evidence shows the completion date met the stated deadline."
                    else:
                        status = "partially_fulfilled"
                        confidence = 0.82
                        rationale = "Local evidence shows the center opened, but after the stated deadline."
                else:
                    if commitment.target_value is None or finding.extracted_value is None:
                        status = "ambiguous"
                        confidence = 0.5
                        rationale = "The target or evidence value is missing."
                    else:
                        output = compare_numeric_outcome(
                            operator=commitment.target_operator,
                            target_value=commitment.target_value,
                            actual_value=finding.extracted_value,
                        )
                        check = ctx.check(
                            commitment_id=commitment.id,
                            check_type="numeric",
                            inputs={
                                "operator": commitment.target_operator,
                                "target_value": str(commitment.target_value),
                                "actual_value": str(finding.extracted_value),
                                "unit": finding.extracted_unit or commitment.metric_unit,
                            },
                            output=output,
                            passed=bool(output["passed"]),
                        )
                        checks.append(check)
                        ctx.tool_call(
                            agent_name=self.name,
                            tool_name="compare_numeric_outcome",
                            inputs=check.inputs,
                            output=output,
                            input_refs=[commitment.id, finding.id],
                        )
                        ratio = Decimal(output["actual_to_target_ratio"])
                        if output["passed"]:
                            status = "fulfilled"
                            confidence = 0.9
                            rationale = "Local evidence value met or exceeded the commitment target."
                        elif commitment.partial_credit_allowed and ratio >= Decimal("0.5"):
                            status = "partially_fulfilled"
                            confidence = 0.8
                            rationale = "Local evidence shows partial progress but not the full target."
                        else:
                            status = "contradicted"
                            confidence = 0.9
                            rationale = "Local evidence value did not meet the stated threshold."

            score = self._score_for_status(status, findings)
            score_check = ctx.check(
                commitment_id=commitment.id,
                check_type="score",
                inputs={"status": status, "evidence_finding_ids": [item.id for item in findings]},
                output=_model_to_dict(score),
                passed=score.reliability_score >= 0.5,
            )
            checks.append(score_check)
            commitment.status = status
            commitment.updated_at = datetime.now(UTC)
            result = VerificationResult(
                id=f"verification_{commitment.id}",
                commitment_id=commitment.id,
                status=status,
                confidence=confidence,
                score_breakdown=score,
                rationale=rationale,
                evidence_finding_ids=[finding.id for finding in findings],
                deterministic_check_ids=[check.id for check in checks],
                requires_human_review=status in {"contradicted", "ambiguous", "unverifiable"}
                or confidence < 0.75,
            )
            ctx.verification_results.append(result)
            ctx.state.verification_result_ids.append(result.id)
            for finding in findings:
                finding.supports_status = status
            ctx.evidence_lineage.append(
                EvidenceLineage(
                    commitment_id=commitment.id,
                    evidence_finding_ids=[finding.id for finding in findings],
                    evidence_source_ids=[finding.evidence_source_id for finding in findings],
                    citations=[finding.citation for finding in findings],
                )
            )
            ctx.audit(
                agent_name=self.name,
                action="classify_commitment",
                status="completed",
                entity_type="verification",
                entity_id=result.id,
                input_refs=[commitment.id, *result.evidence_finding_ids],
                output_refs=[result.id, *result.deterministic_check_ids],
                message=f"Assigned status {status} using deterministic checks and cited evidence.",
            )

    def _score_for_status(
        self, status: FinalStatus, findings: list[EvidenceFinding]
    ) -> ScoreBreakdown:
        outcome = {
            "fulfilled": 1.0,
            "partially_fulfilled": 0.55,
            "pending": 0.5,
            "ambiguous": 0.25,
            "unverifiable": 0.1,
            "contradicted": 0.0,
        }[status]
        source_quality = max((finding.source_quality_score for finding in findings), default=0.0)
        completeness = 1.0 if findings else 0.0
        deadline = {
            "fulfilled": 1.0,
            "partially_fulfilled": 0.5,
            "pending": 0.5,
            "ambiguous": 0.25,
            "unverifiable": 0.0,
            "contradicted": 0.0,
        }[status]
        contradiction = 0.0 if status == "contradicted" else 1.0
        return calculate_reliability_score(
            outcome_match_score=outcome,
            source_quality_score=source_quality,
            deadline_adherence_score=deadline,
            contradiction_score=contradiction,
            evidence_completeness_score=completeness,
        )


class FinancialRiskAgent(BaseAgent):
    name = "Financial Risk Agent"
    step = "financial_risk"

    def run(self, ctx: WorkflowContext, case: dict[str, Any]) -> None:
        for result in ctx.verification_results:
            commitment = next(item for item in ctx.commitments if item.id == result.commitment_id)
            findings = [
                finding
                for finding in ctx.evidence_findings
                if finding.commitment_id == commitment.id
            ]
            records = [
                record
                for record in ctx.evidence_repository
                if record.id in {finding.evidence_source_id for finding in findings}
            ]
            categories = sorted(
                {
                    category
                    for record in records
                    for category in record.risk_categories
                }
            )
            if not categories:
                categories = ["operational_delivery"]

            exposure = None
            exposure_unit = None
            risk_level: RiskLevel = "low"
            if result.status == "contradicted" and (
                "liquidity" in categories or "leverage" in categories
            ):
                risk_level = "high"
                if commitment.target_value is not None and findings and findings[0].extracted_value is not None:
                    exposure = max(Decimal("0"), commitment.target_value - findings[0].extracted_value)
                    exposure_unit = commitment.metric_unit
            elif result.status in {"partially_fulfilled", "ambiguous", "unverifiable"}:
                risk_level = "medium"

            check = ctx.check(
                commitment_id=commitment.id,
                check_type="risk",
                inputs={
                    "status": result.status,
                    "risk_categories": categories,
                    "target_value": str(commitment.target_value) if commitment.target_value is not None else None,
                    "actual_value": str(findings[0].extracted_value) if findings and findings[0].extracted_value is not None else None,
                },
                output={
                    "risk_level": risk_level,
                    "exposure_estimate": str(exposure) if exposure is not None else None,
                    "exposure_unit": exposure_unit,
                },
                passed=risk_level not in {"high", "critical"},
            )
            ctx.tool_call(
                agent_name=self.name,
                tool_name="calculate_financial_exposure",
                inputs=check.inputs,
                output=check.output,
                input_refs=[commitment.id, result.id],
            )
            assessment = RiskAssessment(
                id=f"risk_{commitment.id}",
                commitment_id=commitment.id,
                verification_result_id=result.id,
                risk_level=risk_level,
                risk_categories=categories,
                exposure_estimate=exposure,
                exposure_unit=exposure_unit,
                rationale=self._risk_rationale(result.status, risk_level, categories, exposure, exposure_unit),
                deterministic_check_ids=[check.id],
            )
            ctx.risk_assessments.append(assessment)
            ctx.state.risk_assessment_ids.append(assessment.id)
            ctx.audit(
                agent_name=self.name,
                action="assess_risk",
                status="completed",
                entity_type="risk",
                entity_id=assessment.id,
                input_refs=[commitment.id, result.id],
                output_refs=[assessment.id, check.id],
                message="Estimated business impact using configured deterministic rules only.",
            )

    def _risk_rationale(
        self,
        status: FinalStatus,
        risk_level: RiskLevel,
        categories: list[str],
        exposure: Decimal | None,
        exposure_unit: str | None,
    ) -> str:
        base = f"Risk level {risk_level} based on status {status} and categories {', '.join(categories)}."
        if exposure is not None:
            return f"{base} Deterministic threshold gap is {exposure} {exposure_unit}; no forecast was performed."
        return f"{base} No unsupported financial forecast was performed."


class GovernanceReviewAgent(BaseAgent):
    name = "Governance Review Agent"
    step = "governance_review"

    def run(self, ctx: WorkflowContext, case: dict[str, Any]) -> None:
        for result in ctx.verification_results:
            risk = next(item for item in ctx.risk_assessments if item.verification_result_id == result.id)
            reasons: list[str] = []
            if result.status in {"contradicted", "ambiguous", "unverifiable"}:
                reasons.append(f"status is {result.status}")
            if result.confidence < 0.75:
                reasons.append("verification confidence below 0.75")
            if result.score_breakdown.evidence_completeness_score < 0.65:
                reasons.append("evidence completeness below 0.65")
            if risk.risk_level in {"high", "critical"}:
                reasons.append(f"risk severity is {risk.risk_level}")
            if result.score_breakdown.source_quality_score < 0.6:
                reasons.append("source quality below 0.60")

            requires_review = bool(reasons)
            check = ctx.check(
                commitment_id=result.commitment_id,
                check_type="review",
                inputs={
                    "status": result.status,
                    "confidence": result.confidence,
                    "risk_level": risk.risk_level,
                    "source_quality_score": result.score_breakdown.source_quality_score,
                    "evidence_completeness_score": result.score_breakdown.evidence_completeness_score,
                },
                output={"requires_human_review": requires_review, "reasons": reasons},
                passed=not requires_review,
            )
            ctx.tool_call(
                agent_name=self.name,
                tool_name="route_human_review",
                inputs=check.inputs,
                output=check.output,
                input_refs=[result.commitment_id, result.id, risk.id],
            )
            decision = ReviewDecision(
                id=f"review_{result.commitment_id}",
                commitment_id=result.commitment_id,
                verification_result_id=result.id,
                requires_human_review=requires_review,
                review_state="queued" if requires_review else "not_required",
                reasons=reasons,
            )
            ctx.review_decisions.append(decision)
            if requires_review:
                ctx.state.human_review_required = True
                ctx.state.review_task_ids.append(decision.id)
            ctx.audit(
                agent_name=self.name,
                action="route_review",
                status="completed",
                entity_type="review",
                entity_id=decision.id,
                input_refs=[result.commitment_id, result.id, risk.id],
                output_refs=[decision.id, check.id],
                message="Applied confidence, evidence completeness, source quality, and risk thresholds.",
            )
        ctx.report = build_research_report(ctx)
        ctx.audit(
            agent_name=self.name,
            action="generate_report",
            status="completed",
            entity_type="report",
            entity_id=ctx.report.id,
            output_refs=[ctx.report.id],
            message="Generated governed research report with evidence citations and review state.",
        )


def build_research_report(ctx: WorkflowContext) -> ResearchReport:
    source = ctx.source_document
    title = (
        f"CommitLens AI Report: {source.company} - {source.title}"
        if source
        else "CommitLens AI Report"
    )
    entries: list[CommitmentReportEntry] = []
    for commitment in ctx.commitments:
        verification = next(item for item in ctx.verification_results if item.commitment_id == commitment.id)
        risk = next(item for item in ctx.risk_assessments if item.commitment_id == commitment.id)
        review = next(item for item in ctx.review_decisions if item.commitment_id == commitment.id)
        lineage = next(item for item in ctx.evidence_lineage if item.commitment_id == commitment.id)
        entries.append(
            CommitmentReportEntry(
                commitment_id=commitment.id,
                statement=commitment.statement_text,
                status=verification.status,
                reliability_score=verification.score_breakdown.reliability_score,
                evidence_citations=lineage.citations,
                risk_level=risk.risk_level,
                human_review_required=review.requires_human_review,
                rationale=verification.rationale,
            )
        )
    summary = (
        f"Processed {len(entries)} measurable commitments from local demo evidence. "
        "All classifications are based on deterministic date, numeric, source-quality, "
        "score, risk, and review checks. The workflow does not assess speaker intent "
        "or use facial expression, vocal stress, sentiment, hesitation, blinking, or body language."
    )
    return ResearchReport(
        id=f"report_{ctx.state.run_id}",
        run_id=ctx.state.run_id,
        title=title,
        executive_summary=summary,
        commitment_results=entries,
        disabled_components=ctx.state.disabled_components,
        mocked_components=ctx.state.mocked_components,
        audit_event_count=len(ctx.audit_events),
    )


WORKFLOW_RUN_STORE: dict[str, WorkflowRunResult] = {}


def run_commitlens_workflow(
    case_id: str = "demo-democorp-q2-2026",
    event_sink: Callable[[AuditEvent], None] | None = None,
    case: dict[str, Any] | None = None,
) -> WorkflowRunResult:
    # A caller may pass an assembled case dict (e.g. built from a pasted
    # transcript); otherwise load the curated demo fixture by id.
    if case is None:
        case = _load_demo_case(case_id)
    ctx = WorkflowContext(case_id=case_id, event_sink=event_sink)
    ctx.touch("workflow", "running")
    ctx.audit(
        agent_name="Workflow Runner",
        action="start",
        status="started",
        entity_type="workflow",
        message="Started CommitLens AI deterministic multi-agent workflow.",
    )
    agents: list[BaseAgent] = [
        IntakeAgent(),
        CommitmentExtractionAgent(),
        EvidenceResearchAgent(),
        VerificationAgent(),
        FinancialRiskAgent(),
        GovernanceReviewAgent(),
    ]
    try:
        for agent in agents:
            agent.run_with_retries(ctx, case)
        ctx.touch("completed", "completed")
        ctx.audit(
            agent_name="Workflow Runner",
            action="complete",
            status="completed",
            entity_type="workflow",
            output_refs=[ctx.report.id] if ctx.report else [],
            message="CommitLens AI workflow completed.",
        )
    except WorkflowBlocked:
        ctx.touch(ctx.state.current_step, "blocked")
    except Exception:
        ctx.touch(ctx.state.current_step, "failed")
    result = ctx.result()
    WORKFLOW_RUN_STORE[result.state.run_id] = result
    return result


def get_workflow_run(run_id: str) -> WorkflowRunResult | None:
    return WORKFLOW_RUN_STORE.get(run_id)
