import logging
import os
from contextlib import asynccontextmanager
from datetime import date

from fastapi import FastAPI, HTTPException
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware

from commitlens_workflow import run_commitlens_workflow
from commitment_extraction import (
    LLMExtractionError,
    build_transcript_case,
    detect_issuer,
    extract_commitment_hints,
    extract_commitments_hybrid,
    is_meaningful_commitment,
    looks_generic_company,
    split_transcript_into_passages,
)
from commitment_scoring import (
    CommitmentScoreInput,
    calculate_commitment_reliability_score,
)
from database import (
    database_status,
    initialize_database,
)
from evidence_search import EvidenceSearchError, verify_commitment
from llm_providers import build_provider
from runtime_config import (
    DISABLED_IN_DEMO,
    MOCKED_IN_DEMO,
    evidence_search_enabled,
    get_app_mode,
    model_provider_status,
    parse_cors_origins,
    url_ingestion_enabled,
)
from structures import (
    TranscriptIntakeRequest,
    UrlIngestRequest,
    WebVerifyRequest,
)
from url_ingestion import IngestionError, ingest_url

logger = logging.getLogger(__name__)

COMMITMENT_STATUSES = [
    "fulfilled",
    "partially_fulfilled",
    "contradicted",
    "pending",
    "ambiguous",
    "unverifiable",
]


def _status_counts_from_workflow(result) -> dict[str, int]:
    # Market signals (survey/third-party statements) are not the issuer's own
    # commitments, so they are excluded from the status tallies and score.
    counts = dict.fromkeys(COMMITMENT_STATUSES, 0)
    for commitment in result.commitments:
        if getattr(commitment, "is_market_signal", False):
            continue
        if commitment.status in counts:
            counts[commitment.status] += 1
    return counts


def _commitment_statuses_from_workflow(result) -> dict[str, str]:
    return {
        commitment.id: commitment.status
        for commitment in result.commitments
        if not getattr(commitment, "is_market_signal", False)
    }


def _aggregate_commitment_reliability_score(result) -> dict:
    score_inputs = [
        CommitmentScoreInput(
            status=verification.status,
            deadline_adherence=verification.score_breakdown.deadline_adherence_score,
            evidence_completeness=verification.score_breakdown.evidence_completeness_score,
            source_quality=verification.score_breakdown.source_quality_score,
            unsupported_or_ambiguous=verification.status in {"ambiguous", "unverifiable"},
        )
        for verification in result.verification_results
    ]
    return jsonable_encoder(calculate_commitment_reliability_score(score_inputs))


@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_database()
    yield


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=parse_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    app_mode = get_app_mode()
    provider_status = model_provider_status()
    db_status = database_status()
    return {
        "status": "ok" if db_status["connected"] else "degraded",
        "application_mode": app_mode,
        "database": db_status,
        "model_provider": provider_status,
        "disabled_components": DISABLED_IN_DEMO if app_mode == "demo" else [],
        "mocked_components": MOCKED_IN_DEMO if app_mode == "demo" else provider_status.get("mocked_components", []),
    }


# ========== URL ingestion (opt-in) ==========


@app.post("/ingest/url")
def ingest_from_url(payload: UrlIngestRequest):
    """Fetch transcript text from a public YouTube or article URL (opt-in).

    Performs a live network request, so it is disabled unless ENABLE_URL_INGESTION is
    set. Returns extracted text plus a company/title/date suggestion for the user to
    review; it does not run the workflow. Never downloads video/audio or persists data.
    """
    if not url_ingestion_enabled():
        raise HTTPException(
            status_code=403,
            detail=(
                "URL ingestion is disabled. It makes live network requests, so set "
                "ENABLE_URL_INGESTION=1 in backend/api/.env to enable it. You can "
                "always paste transcript text manually instead."
            ),
        )
    try:
        return ingest_url(payload.url.strip())
    except IngestionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


# Bound how many commitments are web-verified per request to keep it responsive
# (each is ~1 search + 1 model judgment).
WEB_VERIFY_MAX = 10


@app.post("/commitments/verify-web")
def verify_commitments_web(payload: WebVerifyRequest):
    """Search the web for evidence and judge each commitment (opt-in).

    Live network + LLM judgment; numeric comparison stays deterministic. Every finding
    carries its source URL and quote. Disabled unless ENABLE_EVIDENCE_SEARCH=1.
    """
    if not evidence_search_enabled():
        raise HTTPException(
            status_code=403,
            detail=(
                "Web evidence search is disabled. It makes live web requests, so set "
                "ENABLE_EVIDENCE_SEARCH=1 in backend/api/.env to enable it."
            ),
        )
    provider_name = (os.getenv("LLM_PROVIDER") or "mock").lower()
    if provider_name not in ("ollama", "groq"):
        raise HTTPException(
            status_code=422,
            detail=(
                "Web evidence search needs a language model to judge evidence. Set "
                "LLM_PROVIDER=ollama (with Ollama running) or groq."
            ),
        )
    as_of_date = payload.as_of_date or date.today().isoformat()
    _validate_iso_date(as_of_date)
    provider = build_provider(provider_name)

    results = []
    for commitment in payload.commitments[:WEB_VERIFY_MAX]:
        try:
            finding = verify_commitment(
                company=payload.company,
                statement=commitment.statement_text,
                metric_name=commitment.metric_name,
                target_operator=commitment.target_operator,
                target_value=commitment.target_value,
                metric_unit=commitment.metric_unit,
                deadline=commitment.deadline,
                as_of_date=as_of_date,
                provider=provider,
            )
        except EvidenceSearchError as exc:
            finding = {"status": "search_error", "reasoning": str(exc)}
        results.append({"commitment_id": commitment.id, **finding})

    return {
        "results": results,
        "as_of_date": as_of_date,
        "verified_count": len(results),
        "truncated": len(payload.commitments) > WEB_VERIFY_MAX,
        "provider": f"{provider_name}:{provider.model_name}",
    }


# ========== Transcript intake (automated extraction) ==========


def _validate_iso_date(value: str) -> None:
    try:
        date.fromisoformat(value)
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail="Dates must be ISO format (YYYY-MM-DD).",
        ) from exc


def _resolve_company(company: str, passages: list[dict]) -> str:
    """Return the issuer, overriding a generic channel-style guess (e.g. a YouTube
    channel name like "Business Presentations") with one detected from the transcript
    when a real LLM provider is configured. A correct company name is essential — the
    web verifier rejects evidence that is not about it.
    """
    if not looks_generic_company(company):
        return company
    provider_name = (os.getenv("LLM_PROVIDER") or "mock").lower()
    if provider_name in ("ollama", "groq"):
        try:
            detected = detect_issuer(passages, build_provider(provider_name))
        except Exception:
            detected = ""
        if detected and not looks_generic_company(detected):
            return detected
    return company


def _drop_non_commitments(hints: list[dict]) -> list[dict]:
    """Remove qualitative fluff a model emits as pseudo-commitments (e.g.
    ``unknown >= 0`` for "we plan to change that") so only genuinely measurable
    targets — a real number with a metric or a real unit — reach the ledger.
    """
    return [hint for hint in hints if is_meaningful_commitment(hint)]


def _extract_transcript_hints(
    passages: list[dict], reference_date: date
) -> tuple[list[dict], str, str | None]:
    """Extract commitment hints, choosing the engine from runtime config.

    Uses the LLM provider (Ollama/Groq) when configured; on any LLM failure it falls
    back to the deterministic parser and reports the error transparently rather than
    fabricating results. Transcript intake is a distinct, user-initiated feature, so
    it honors LLM_PROVIDER independently of APP_MODE (the fixture-based demo stays
    deterministic regardless). Returns (hints, engine_label, llm_error).
    """
    provider_name = (os.getenv("LLM_PROVIDER") or "mock").lower()
    if provider_name in ("ollama", "groq"):
        # Hybrid: the parser scans the whole transcript for candidate sentences, then
        # the LLM refines only those (small input -> fast, works at any length).
        provider = build_provider(provider_name)
        try:
            hints = _drop_non_commitments(
                extract_commitments_hybrid(passages, reference_date, provider)
            )
            if any(hint["measurable"] for hint in hints):
                return hints, f"{provider_name}:{provider.model_name}", None
            # The model kept nothing measurable; fall back to raw parser candidates
            # rather than reporting empty on the model's behalf.
            return (
                _drop_non_commitments(extract_commitment_hints(passages, reference_date)),
                "deterministic_parser",
                f"{provider_name} kept no measurable commitments; used the parser.",
            )
        except LLMExtractionError as exc:
            return (
                _drop_non_commitments(extract_commitment_hints(passages, reference_date)),
                "deterministic_parser",
                str(exc),
            )

    return (
        _drop_non_commitments(extract_commitment_hints(passages, reference_date)),
        "deterministic_parser",
        None,
    )


@app.post("/commitments/extract-preview")
def extract_commitments_preview(payload: TranscriptIntakeRequest):
    """Extract candidate commitments from a raw transcript without running the full
    workflow. Uses the deterministic parser by default, or the configured LLM
    provider (Ollama/Groq) outside demo mode. Numbers and dates are always parsed
    deterministically.
    """
    _validate_iso_date(payload.publication_date)
    passages = split_transcript_into_passages(
        payload.transcript, default_speaker=payload.executive
    )
    hints, engine, llm_error = _extract_transcript_hints(
        passages, date.fromisoformat(payload.publication_date)
    )
    measurable = [h for h in hints if h["measurable"]]
    return {
        "extraction_engine": engine,
        "llm_error": llm_error,
        "external_calls_made": engine.startswith(("ollama", "groq")),
        "passage_count": len(passages),
        "candidate_count": len(hints),
        "measurable_count": len(measurable),
        "commitments": hints,
        "note": (
            "Numbers and dates are parsed deterministically regardless of engine. "
            "Set APP_MODE=local and LLM_PROVIDER=ollama for model-assisted extraction."
        ),
    }


@app.post("/workflow-runs/from-transcript")
def run_workflow_from_transcript(payload: TranscriptIntakeRequest):
    """Run the full CommitLens multi-agent workflow on a pasted transcript.

    With no evidence supplied, commitments resolve to pending/unverifiable rather
    than being scored as failures. All dates, numbers, and scores stay deterministic.
    """
    _validate_iso_date(payload.publication_date)
    as_of_date = payload.as_of_date or date.today().isoformat()
    _validate_iso_date(as_of_date)

    # The executive is optional; when unknown, attribute commitments to the company.
    executive = payload.executive.strip() or f"{payload.company.strip()} representative"

    passages = split_transcript_into_passages(
        payload.transcript, default_speaker=executive
    )
    # Correct a generic/mis-detected company (e.g. a YouTube channel name) from the
    # transcript itself; the web verifier depends on a real issuer name.
    company = _resolve_company(payload.company.strip(), passages)
    if not payload.executive.strip():
        executive = f"{company} representative"
    hints, engine, llm_error = _extract_transcript_hints(
        passages, date.fromisoformat(payload.publication_date)
    )
    if not hints:
        raise HTTPException(
            status_code=422,
            detail=(
                "No commitments could be extracted from the transcript. CommitLens "
                "looks for measurable commitments about a company's own targets (a "
                "metric, a number, and a deadline, e.g. 'we expect revenue to grow "
                "20% by fiscal 2026'). This source may be general commentary or "
                "advice rather than an earnings call, investor day, or guidance "
                "segment."
            ),
        )
    case = build_transcript_case(
        transcript=payload.transcript,
        company=company,
        executive=executive,
        publication_date=payload.publication_date,
        as_of_date=as_of_date,
        title=payload.title,
        ticker=payload.ticker,
        commitment_hints=hints,
    )
    issuer_id = case["source_document"]["issuer_id"]
    result = run_commitlens_workflow(case_id=f"transcript-{issuer_id}", case=case)
    if result.state.status == "failed":
        raise HTTPException(status_code=500, detail=result.state.errors)
    if result.state.status == "blocked":
        raise HTTPException(status_code=422, detail=result.state.errors)

    # Return the same shape as the demo endpoints so a transcript run drives all the
    # existing dashboard views (overview, ledger, detail, evidence, agents, report).
    actual_counts = _status_counts_from_workflow(result)
    non_measurable = [c.id for c in result.candidates if not c.measurable]
    return {
        "status": result.state.status,
        "case_id": f"transcript-{issuer_id}",
        "company": result.source_document.company if result.source_document else payload.company,
        "app_mode": get_app_mode(),
        "external_calls_made": engine.startswith(("ollama", "groq")),
        "documents_loaded": ["(pasted transcript)"],
        "missing_documents": [],
        "expected_status_counts": actual_counts,
        "actual_status_counts": actual_counts,
        "actual_commitment_statuses": _commitment_statuses_from_workflow(result),
        "commitment_reliability_score": _aggregate_commitment_reliability_score(result),
        "non_measurable_candidates": non_measurable,
        "matches_expected": True,
        "disabled_components": result.state.disabled_components,
        "mocked_components": result.state.mocked_components,
        "stored_timeline": {
            "run_id": result.state.run_id,
            "audit_event_count": len(result.audit_events),
            "tool_call_count": len(result.tool_calls),
        },
        "final_report": result.report,
        "workflow_result": result,
        "display_label": f"Transcript Analysis ({engine})",
        "extraction_engine": engine,
        "llm_error": llm_error,
    }


