# CommitLens AI

CommitLens AI extracts measurable executive commitments from public company communications — earnings-call transcripts, investor-day remarks, shareholder letters, press releases — and turns them into a cited, auditable ledger with a deterministic reliability score.

The core design rule: **the language model reads language, and deterministic Python owns every number, date, status transition and score.**

## Business Problem

Executives make hundreds of specific, checkable public commitments every year — store counts, margin targets, delivery-coverage promises, supply-chain milestones. Each has a metric, a number, and a deadline. Almost nobody tracks whether they actually happen.

CommitLens turns those statements into tracked objects:

- What was promised, in the executive's exact words?
- What metric, target, comparator, unit and deadline were stated?
- What later public evidence supports, contradicts, or leaves it unresolved?
- What should a human analyst review rather than the system decide alone?

## Multi-Agent Architecture

Six agents run in a fixed sequence, coordinated by an explicit workflow runner in `backend/api/commitlens_workflow.py`. There is no agent framework dependency — the steps and branches are known, so they are written directly.

```mermaid
flowchart LR
  A[Intake] --> B[Commitment Extraction]
  B --> C[Evidence Research]
  C --> D[Verification]
  D --> E[Financial Risk]
  E --> F[Governance Review]
  F --> G[Research Report]

  T[Deterministic Python tools] --> D
  T --> E
  T --> F
```

| Agent | Responsibility |
|---|---|
| Intake | Validates issuer, speaker, source and publication date; splits text into traceable passages. |
| Commitment Extraction | Separates measurable commitments from opinion and backward-looking results. |
| Evidence Research | Retrieves candidate evidence and returns it with citations; never fabricates a missing source. |
| Verification | Assigns `fulfilled`, `partially_fulfilled`, `contradicted`, `pending`, `ambiguous`, or `unverifiable`. |
| Financial Risk | Maps outcomes to risk categories and severity. |
| Governance Review | Routes low-confidence, high-risk or unsupported conclusions to human review. |

Each agent inherits `BaseAgent`, which wraps execution in start / complete / fail audit events. Every tool call is written to a `ToolCallLog`. Workflow state is persisted after each step.

## Extraction Approach

Long documents (an investor-day transcript runs 45K–230K characters) are handled with a hybrid strategy rather than a single large prompt:

1. A deterministic parser scans the **entire** document and proposes candidate sentences — those containing a number with a unit, a comparator, or a date token.
2. Only those candidates go to the LLM, which normalises them into typed commitments.
3. `is_meaningful_commitment()` drops anything without a real numeric target plus either a named metric or a real unit.

Model input therefore stays roughly constant regardless of document length. The parser is tuned for recall, the model for precision.

## Commitment Reliability Score

Implemented in `backend/api/commitment_scoring.py` as `commitlens_crs_aggregate_v1`:

```text
score = completion_rate               * 0.30
      + partial_fulfillment_rate      * 0.15
      + non_contradiction_rate        * 0.20
      + average_deadline_adherence    * 0.10
      + average_evidence_completeness * 0.10
      + average_source_quality        * 0.10
      + revision_score                * 0.03
      + supported_clarity_score       * 0.02
```

- `pending` and `unverifiable` are **excluded from the scorable denominator**. A commitment that is not yet due is not a miss.
- Below three scorable commitments the API returns `commitmentReliabilityScore: null`, `insufficientEvidence: true`, `confidenceBand: "none"` — no number rather than a misleading one.
- Confidence bands: `none` / `low` / `medium` (≥5 scorable, evidence and source quality ≥0.65) / `high` (≥10 scorable, ≥0.80).

The score weights are a defensible starting point, not calibrated against historical outcomes.

## API Surface

Five endpoints, all in `backend/api/main.py`:

| Endpoint | Does | Live network |
|---|---|---|
| `GET /health` | App mode, DB status, provider status, mocked and disabled components | no |
| `POST /ingest/url` | URL → transcript text plus detected metadata | yes, opt-in |
| `POST /commitments/extract-preview` | Extract candidates without running the workflow | only if a model provider is configured |
| `POST /commitments/verify-web` | Search public evidence and judge each commitment | yes, opt-in |
| `POST /workflow-runs/from-transcript` | Full six-agent run; returns report, statuses and audit counts | only if a model provider is configured |

Guardrails: `verify-web` returns 403 unless `ENABLE_EVIDENCE_SEARCH=1`, and 422 when the provider is `mock` — it refuses to pretend it judged evidence. `workflow-runs/from-transcript` returns 422 with an explanatory message when a document contains no measurable commitments, rather than an empty successful run.

## URL Ingestion

Layered, keyless, opt-in behind `ENABLE_URL_INGESTION=1`. Implemented in `backend/api/url_ingestion.py`.

| Layer | Handles |
|---|---|
| Jina Reader (`r.jina.ai`) | JS-rendered pages; PDFs parsed server-side |
| `trafilatura` | Offline heuristic HTML extraction |
| stdlib `HTMLParser` | Last-resort paragraph extraction |

YouTube URLs use the public oEmbed endpoint plus `youtube-transcript-api` (existing caption tracks only). Nothing downloads video or audio, and fetched content is never persisted to disk.

### Which documents actually work

Measured against real public retail documents:

| Document type | Measurable commitments | Why |
|---|---|---|
| Investor-day / analyst-conference transcript | 11–24 | Forward guidance, dense with targets |
| Annual-report strategy chapter | ~7, high signal ratio | Commitments with little else |
| Earnings **call transcript** | ~7 | Contains forward guidance |
| Earnings **press release** | 0 | Reports results, makes no promises |
| Market commentary / outlook | 0 | Opinion, not commitment |
| Image-based slide deck (17–25 MB) | 0 or ingestion error | No text layer |

Text-native documents in the 45K–230K character range work best.

## Frontend

A single Next.js page (`frontend/app/page.tsx`) with:

- A transcript form that accepts a URL or pasted text
- Overview with status counts, reliability score and provider strip
- Commitment ledger
- Commitment detail with evidence timeline and agent reasoning summary
- Web-verification action and JSON export

There are no separate dashboard routes.

## Local Setup

Prerequisites: macOS or Linux shell, Python 3.10+, Bun (a `frontend/bun.lock` is committed), Node.js.

```sh
cp backend/api/.env.example backend/api/.env
cp frontend/.env.example frontend/.env.local

python3 -m venv backend/api/.venv
. backend/api/.venv/bin/activate
python -m pip install -r backend/api/requirements.txt
deactivate

cd frontend && bun install --frozen-lockfile && cd ..
```

Run both applications:

```sh
./scripts/run_demo.sh     # or: bun run demo
```

- Frontend: `http://127.0.0.1:3000`
- Backend health: `http://127.0.0.1:8000/health`

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `APP_MODE` | `demo` | `demo`, `local`, or `external` |
| `LLM_PROVIDER` | `mock` | `mock`, `ollama`, or `groq` |
| `DATABASE_URL` | — | Falls back to SQLite when unset |
| `SQLITE_DB_PATH` | `local.db` | SQLite location for demo/local modes |
| `GROQ_API_KEY` | — | Required only when `LLM_PROVIDER=groq` |
| `OLLAMA_BASE_URL` / `OLLAMA_MODEL` | — | Required only when `LLM_PROVIDER=ollama` |
| `ENABLE_URL_INGESTION` | off | Opt-in live URL fetching |
| `ENABLE_EVIDENCE_SEARCH` | off | Opt-in live web evidence search |

The default provider is deterministic, offline, and requires no API key.

## Failure Transparency

When a configured model fails or returns nothing usable, the system falls back to the deterministic parser **and says so** in the response:

```json
{
  "extraction_engine": "deterministic_parser",
  "llm_error": "<provider> kept no measurable commitments; used the parser.",
  "external_calls_made": false
}
```

Both fields are surfaced in the UI. Every run also declares its `mocked_components` and `disabled_components`. A silent degradation is treated as worse than a visible failure.

## Scope Boundaries

Excluded from status and score by design: facial expression, vocal stress, sentiment, blinking, hesitation, body language, and any inference of intent or deception.

CommitLens reports whether a **stated** commitment is **supported by evidence**. It makes no claim about the person who made it. It is a research workflow assistant, not an investment recommendation system or a decision engine.

## Testing

```sh
./scripts/test.sh    # backend compile + 38 backend tests + frontend type-check
./scripts/lint.sh    # currently exits non-zero: 0 errors, 14 warnings
```

Backend tests cover the workflow, scoring, evidence search, provider layer, transcript intake and URL ingestion. The mock provider makes the full six-agent workflow deterministic and therefore assertable end to end.

Not covered: browser end-to-end tests, load testing, accessibility testing.

## Known Gaps

These are accurate as of this checkout. Read this section before demoing.

- **The offline fixture demo path does not run.** `_load_demo_case()` points both bundled case IDs at `backend/api/demo_fixtures/`, and that directory does not exist. **The live URL path is the working path.**
- **`scripts/reset_demo.sh`, `scripts/record_demo.sh` and `scripts/run-complete-demo.sh` fail** — they import `_reset_demo_database` and `run_complete_demo_case` from `main.py`, neither of which exists.
- **Company detection on documents depends on a configured model.** For PDF and Office sources the title heuristic is skipped entirely (a document's title is its filename, not its issuer), so the issuer is read from the body by `detect_issuer`. With `LLM_PROVIDER=mock`, or when the provider is rate-limited, the company comes back empty and the ingestion note asks the user to enter it. Empty and explained, rather than wrong and silent.
- **Groq's free tier is 100,000 tokens per day, org-wide.** A single large investor-day document consumes a meaningful share of that. Key rotation across `GROQ_API_KEY`…`GROQ_API_KEY3` exists in `llm_providers.py`, but the limit is per-organisation, so extra keys from the same org do not raise it. Check remaining quota before demoing.
- **The passage chunker degenerates on very large documents.** A 605K-character extract collapsed into 5 passages and produced 0 candidates, while 226K chunked correctly. The cliff between them has not been located.
- Evidence recall is bounded by free public web search.
- No authentication, authorisation, multi-tenancy, or database migrations.
- Legacy experimental paths remain in the tree: `backend/test`, `backend/discovery`, and generated client compatibility files.
- `arch.jpg` is the original source repository's architecture image and does not depict CommitLens.

## Attribution

This project was built from a cloned hackathon repository that provided the FastAPI backend structure, the Next.js frontend structure, generated API-client conventions, and early data models. The CommitLens workflow, agents, scoring, ingestion, extraction, provider layer and UI are new work on that foundation. The original repository history and inspiration remain attributed; the complete original repository is not claimed as newly authored work.
