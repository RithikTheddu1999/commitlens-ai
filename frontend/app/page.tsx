"use client"

import {
  AlertTriangle,
  Archive,
  CheckCircle2,
  ClipboardCheck,
  Download,
  FileText,
  Info,
  Loader2,
  Play,
  Printer,
  RefreshCcw,
  Search,
  SlidersHorizontal,
} from "lucide-react"
import {
  type ComponentType,
  type Dispatch,
  type ReactNode,
  type SetStateAction,
  useMemo,
  useState,
} from "react"

import { Badge } from "@/components/ui/badge"
import {
  Tooltip as UITooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table"
import { cn } from "@/lib/utils"

type CommitmentStatus =
  | "fulfilled"
  | "on_track"
  | "partially_fulfilled"
  | "contradicted"
  | "pending"
  | "ambiguous"
  | "unverifiable"

type RiskLevel = "low" | "medium" | "high" | "critical"

type Commitment = {
  id: string
  candidate_id: string
  executive_name: string
  statement_text: string
  normalized_commitment: string
  metric_name: string
  metric_unit: string
  target_operator: string
  target_value: string | number | null
  baseline_value: string | number | null
  deadline: string | null
  scope: string | null
  status: CommitmentStatus
  is_market_signal?: boolean
}

type Verification = {
  id: string
  commitment_id: string
  status: CommitmentStatus
  confidence: number
  rationale: string
  evidence_finding_ids: string[]
  deterministic_check_ids: string[]
  requires_human_review: boolean
  score_breakdown: {
    reliability_score: number
    outcome_match_score: number
    source_quality_score: number
    deadline_adherence_score: number
    contradiction_score: number
    evidence_completeness_score: number
  }
}

type EvidenceRecord = {
  id: string
  title: string
  evidence_type: string
  publisher: string
  source_quality_tier: string
  publication_date: string
  metric_name: string
  value: string | number | null
  unit: string | null
  evidence_date: string
  finding_text: string
  local_path: string
  risk_categories: string[]
}

type EvidenceFinding = {
  id: string
  commitment_id: string
  evidence_source_id: string
  finding_text: string
  extracted_metric_name: string
  extracted_value: string | number | null
  extracted_unit: string | null
  evidence_date: string
  source_quality_score: number
  rank_score: number
  citation: string
  supports_status: CommitmentStatus
}

type RiskAssessment = {
  id: string
  commitment_id: string
  risk_level: RiskLevel
  risk_categories: string[]
  exposure_estimate: string | number | null
  exposure_unit: string | null
  rationale: string
}

type ReviewDecision = {
  id: string
  commitment_id: string
  requires_human_review: boolean
  review_state: "not_required" | "queued"
  reasons: string[]
}

type AuditEvent = {
  id: string
  agent_name: string
  action: string
  status: "started" | "completed" | "skipped" | "failed" | "blocked"
  entity_type: string
  entity_id: string | null
  input_refs: string[]
  output_refs: string[]
  message: string
  error_type: string | null
  error_detail: string | null
  created_at: string
}

type ToolCall = {
  id: string
  agent_name: string
  tool_name: string
  input_refs: string[]
  inputs: Record<string, unknown>
  output: Record<string, unknown>
  status: "completed" | "failed"
  created_at: string
}

type Candidate = {
  id: string
  passage_id: string
  statement_text: string
  measurable: boolean
  non_measurable_reason: string | null
}

type WorkflowResult = {
  state: {
    run_id: string
    app_mode: "demo" | "local" | "external"
    llm_provider: "mock" | "ollama" | "groq"
    status: string
    retry_counts: Record<string, number>
    errors: string[]
    human_review_required: boolean
    disabled_components: string[]
    mocked_components: string[]
  }
  source_document: {
    company: string
    ticker: string | null
    executive: string
    title: string
    publication_date: string
    publisher: string
  }
  candidates: Candidate[]
  commitments: Commitment[]
  evidence_repository: EvidenceRecord[]
  evidence_findings: EvidenceFinding[]
  verification_results: Verification[]
  risk_assessments: RiskAssessment[]
  review_decisions: ReviewDecision[]
  audit_events: AuditEvent[]
  tool_calls: ToolCall[]
  final_report?: never
  report: {
    title: string
    executive_summary: string
    commitment_results: {
      commitment_id: string
      statement: string
      status: CommitmentStatus
      reliability_score: number
      evidence_citations: string[]
      risk_level: RiskLevel
      human_review_required: boolean
      rationale: string
    }[]
  }
}

type HealthResponse = {
  application_mode: "demo" | "local" | "external"
  model_provider: {
    configured_provider: string
    effective_provider: string
    available: boolean
    message: string
  }
  disabled_components: string[]
  mocked_components: string[]
}

type DemoResponse = {
  status: string
  case_id: string
  company: string
  app_mode: "demo" | "local" | "external"
  external_calls_made: boolean
  documents_loaded: string[]
  missing_documents: string[]
  expected_status_counts: Record<CommitmentStatus, number>
  actual_status_counts: Record<CommitmentStatus, number>
  commitment_reliability_score: {
    commitmentReliabilityScore: number | null
    confidenceBand: "none" | "low" | "medium" | "high"
    sampleSize: number
    minimumSampleSize: number
    insufficientEvidence: boolean
    componentBreakdown: Record<string, number | null>
    explanations: string[]
  }
  non_measurable_candidates: string[]
  matches_expected: boolean
  disabled_components: string[]
  mocked_components: string[]
  stored_timeline: {
    run_id: string
    audit_event_count: number
    tool_call_count: number
  }
  final_report: WorkflowResult["report"]
  workflow_result: WorkflowResult
  execution_option?: "live_local_run" | "recorded_demonstration_replay"
  recorded_demonstration?: boolean
  display_label?: string
  replay_disclosure?: string
  extraction_engine?: string
  llm_error?: string | null
}

type WebFinding = {
  commitment_id: string
  status: string
  reported_value?: string | null
  reported_unit?: string | null
  period?: string | null
  quote?: string | null
  source?: { url: string; title: string; tier: string } | null
  reasoning?: string
}

const webStatusStyle: Record<string, string> = {
  met: "border-emerald-200 bg-emerald-50 text-emerald-800",
  on_track: "border-emerald-200 bg-emerald-50 text-emerald-800",
  missed: "border-rose-200 bg-rose-50 text-rose-800",
  behind: "border-rose-200 bg-rose-50 text-rose-800",
  contradicted: "border-rose-200 bg-rose-50 text-rose-800",
  no_evidence: "border-stone-200 bg-stone-100 text-stone-700",
  insufficient_evidence: "border-stone-200 bg-stone-100 text-stone-700",
  wrong_period: "border-stone-200 bg-stone-100 text-stone-700",
  search_error: "border-amber-200 bg-amber-50 text-amber-800",
}

const webStatusLabel: Record<string, string> = {
  met: "Met (evidence)",
  on_track: "On track",
  missed: "Missed",
  behind: "Behind",
  contradicted: "Contradicted",
  no_evidence: "No evidence found",
  insufficient_evidence: "Insufficient evidence",
  wrong_period: "No same-period evidence",
  search_error: "Search error",
}

// A web finding's outcome maps onto the commitment status shown on the row and in the
// summary tiles, so the row label never contradicts its own evidence badge.
// ``asOf`` (the run's evaluation date) decides the no-evidence case: a commitment whose
// deadline has not passed is simply not due yet (Pending), not Unverifiable — searching
// and finding nothing for a 2030 target must not downgrade it.
function webToCommitmentStatus(
  status: string | undefined,
  deadline?: string | null,
  asOf?: string,
): CommitmentStatus {
  switch (status) {
    case "met":
      return "fulfilled"
    case "on_track":
      return "on_track"
    case "missed":
    case "behind":
    case "contradicted":
      return "contradicted"
    default: {
      // No usable same-period evidence. Not-yet-due → Pending; past-due → Unverifiable.
      if (deadline && asOf && deadline > asOf) return "pending"
      return "unverifiable"
    }
  }
}

type ViewKey = "overview" | "ledger" | "detail"

const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_BASE_URL?.replace(/\/$/, "") ||
  "http://127.0.0.1:8000"

const views: { key: ViewKey; label: string; icon: ComponentType<{ className?: string }> }[] = [
  { key: "overview", label: "Executive Overview", icon: SlidersHorizontal },
  { key: "ledger", label: "Commitment Ledger", icon: ClipboardCheck },
  { key: "detail", label: "Commitment Detail", icon: FileText },
]

const statusLabels: Record<CommitmentStatus, string> = {
  fulfilled: "Fulfilled",
  on_track: "On track",
  partially_fulfilled: "Partially fulfilled",
  contradicted: "Contradicted",
  pending: "Pending",
  ambiguous: "Ambiguous",
  unverifiable: "Unverifiable",
}

const statusStyles: Record<CommitmentStatus, string> = {
  fulfilled: "border-emerald-200 bg-emerald-50 text-emerald-800",
  on_track: "border-teal-200 bg-teal-50 text-teal-800",
  partially_fulfilled: "border-sky-200 bg-sky-50 text-sky-800",
  contradicted: "border-rose-200 bg-rose-50 text-rose-800",
  pending: "border-amber-200 bg-amber-50 text-amber-800",
  ambiguous: "border-zinc-200 bg-zinc-100 text-zinc-800",
  unverifiable: "border-stone-200 bg-stone-100 text-stone-800",
}

// Plain-language explanation of each status, surfaced on hover so a reader knows
// exactly what the label means (e.g. why "On track" is not the same as "Fulfilled").
const statusDescriptions: Record<CommitmentStatus, string> = {
  fulfilled:
    "The deadline has passed and web evidence shows the target was met.",
  on_track:
    "Web evidence shows the target is currently being met, but the deadline has not passed yet — so it is not final.",
  partially_fulfilled:
    "Some, but not all, of the target was achieved.",
  contradicted:
    "Web evidence shows the target was missed or is behind.",
  pending:
    "The deadline has not passed yet and no confirming evidence was found — it is not yet due.",
  ambiguous:
    "Evidence was found but it is unclear whether the target was met.",
  unverifiable:
    "No usable web evidence was found to confirm or refute this commitment.",
}

const riskStyles: Record<RiskLevel, string> = {
  low: "border-emerald-200 bg-emerald-50 text-emerald-800",
  medium: "border-amber-200 bg-amber-50 text-amber-800",
  high: "border-rose-200 bg-rose-50 text-rose-800",
  critical: "border-red-300 bg-red-100 text-red-900",
}

function formatMetricName(value: string) {
  return value.replaceAll("_", " ")
}

function humanizeNumber(n: number): string {
  const abs = Math.abs(n)
  const fmt = (x: number) => (Number.isInteger(x) ? x.toFixed(0) : x.toFixed(1))
  if (abs >= 1e12) return `${fmt(n / 1e12)}T`
  if (abs >= 1e9) return `${fmt(n / 1e9)}B`
  if (abs >= 1e6) return `${fmt(n / 1e6)}M`
  return new Intl.NumberFormat("en").format(n)
}

function formatValue(value: string | number | null, unit?: string | null) {
  if (value === null || value === undefined || value === "") {
    return "Not disclosed"
  }
  const rawUnit = (unit ?? "").replaceAll("_", " ").trim()
  // "count"/"unknown" are internal placeholders, not units a reader needs to see.
  const cleanUnit = ["count", "unknown"].includes(rawUnit.toLowerCase()) ? "" : rawUnit
  const num = typeof value === "number" ? value : Number(value)
  const isNumeric = Number.isFinite(num) && String(value).trim() !== ""
  const isPercent = cleanUnit === "%" || cleanUnit.toLowerCase() === "bps"
  if (isNumeric && !isPercent && Math.abs(num) >= 1e6) {
    const lower = cleanUnit.toLowerCase()
    if (["usd", "currency", "dollars", "dollar", "us dollars"].includes(lower)) {
      return `$${humanizeNumber(num)}`
    }
    return `${humanizeNumber(num)}${cleanUnit ? ` ${cleanUnit}` : ""}`
  }
  return `${value}${cleanUnit ? ` ${cleanUnit}` : ""}`
}

function formatDate(value: string | null) {
  if (!value) {
    return "No deadline"
  }
  return new Intl.DateTimeFormat("en", {
    year: "numeric",
    month: "short",
    day: "numeric",
  }).format(new Date(`${value}T00:00:00`))
}

function confidenceLabel(value: number) {
  if (value >= 0.85) return "High"
  if (value >= 0.7) return "Medium"
  return "Low"
}

function Section({
  title,
  action,
  children,
}: {
  title: string
  action?: ReactNode
  children: ReactNode
}) {
  return (
    <section className="rounded-lg border border-slate-200 bg-white">
      <div className="flex min-h-14 flex-wrap items-center justify-between gap-3 border-b border-slate-200 px-4 py-3">
        <h2 className="text-base font-semibold text-slate-950">{title}</h2>
        {action}
      </div>
      <div className="p-4">{children}</div>
    </section>
  )
}

function MetricTile({
  label,
  value,
  tone = "neutral",
  hint,
}: {
  label: string
  value: string | number
  tone?: "neutral" | "good" | "warn" | "bad"
  hint?: string
}) {
  const toneClass = {
    neutral: "border-slate-200 bg-white",
    good: "border-emerald-200 bg-emerald-50",
    warn: "border-amber-200 bg-amber-50",
    bad: "border-rose-200 bg-rose-50",
  }[tone]
  return (
    <div className={cn("rounded-lg border p-4", toneClass)}>
      <div className="flex items-center gap-1 text-xs font-medium uppercase text-slate-500">
        {label}
        {hint ? (
          <UITooltip>
            <TooltipTrigger asChild>
              <button
                aria-label={`What does ${label} mean?`}
                className="cursor-help text-slate-400 hover:text-slate-600"
                type="button"
              >
                <Info className="size-3.5" />
              </button>
            </TooltipTrigger>
            <TooltipContent className="max-w-xs normal-case">{hint}</TooltipContent>
          </UITooltip>
        ) : null}
      </div>
      <div className="mt-2 text-2xl font-semibold text-slate-950">{value}</div>
    </div>
  )
}

function EmptyState({ onAnalyze }: { onAnalyze: () => void }) {
  return (
    <div className="flex min-h-[520px] items-center justify-center rounded-lg border border-dashed border-slate-300 bg-white px-6 text-center">
      <div className="max-w-xl">
        <h1 className="text-3xl font-semibold text-slate-950">
          CommitLens AI executive commitment monitor
        </h1>
        <p className="mt-3 text-sm leading-6 text-slate-600">
          Paste an earnings-call, investor-day, or press-release transcript — or
          fetch one from a URL. CommitLens extracts the measurable commitments
          management stated and verifies each against web evidence. Numbers, dates,
          and scoring are computed deterministically.
        </p>
        <div className="mt-6 flex justify-center">
          <Button
            className="bg-slate-950 text-white hover:bg-slate-800"
            onClick={onAnalyze}
          >
            <FileText className="size-4" />
            Analyze Transcript
          </Button>
        </div>
      </div>
    </div>
  )
}

function LoadingState() {
  return (
    <div className="rounded-lg border border-slate-200 bg-white p-5">
      <div className="flex items-center gap-3 text-sm font-medium text-slate-700">
        <Loader2 className="size-4 animate-spin" />
        Analyzing the transcript — extracting commitments and computing
        deterministic metrics, dates, and scores.
      </div>
      <div className="mt-4 grid gap-3 lg:grid-cols-4">
        {[0, 1, 2, 3].map((item) => (
          <div key={item} className="h-24 animate-pulse rounded-lg bg-slate-100" />
        ))}
      </div>
    </div>
  )
}

function ErrorState({ message }: { message: string }) {
  // "No measurable commitments" is an expected outcome for many sources (general
  // commentary, advice, Q&A), not a failure. Present it as informational guidance.
  const noCommitments = /no commitments could be extracted/i.test(message)
  if (noCommitments) {
    return (
      <div className="rounded-lg border border-amber-200 bg-amber-50 p-4 text-amber-900">
        <div className="flex items-start gap-3">
          <AlertTriangle className="mt-0.5 size-5" />
          <div>
            <div className="font-semibold">No measurable commitments found</div>
            <p className="mt-1 text-sm">
              CommitLens looks for measurable commitments a company makes about its
              own targets — a metric, a number, and a deadline (e.g. &ldquo;we expect
              revenue to grow 20% by fiscal 2026&rdquo;). This source doesn&rsquo;t
              appear to contain any. Try an earnings call, investor day, or
              guidance/outlook segment rather than general commentary or advice.
            </p>
          </div>
        </div>
      </div>
    )
  }
  return (
    <div className="rounded-lg border border-rose-200 bg-rose-50 p-4 text-rose-900">
      <div className="flex items-start gap-3">
        <AlertTriangle className="mt-0.5 size-5" />
        <div>
          <div className="font-semibold">Run couldn&rsquo;t complete</div>
          <p className="mt-1 text-sm">{message}</p>
        </div>
      </div>
    </div>
  )
}

function StatusBadge({ status }: { status: CommitmentStatus }) {
  return (
    <UITooltip>
      <TooltipTrigger asChild>
        <Badge
          className={cn("cursor-help border gap-1", statusStyles[status])}
          variant="outline"
        >
          {statusLabels[status]}
          <Info className="size-3 opacity-60" />
        </Badge>
      </TooltipTrigger>
      <TooltipContent className="max-w-xs">
        {statusDescriptions[status]}
      </TooltipContent>
    </UITooltip>
  )
}

function RiskBadge({ level }: { level: RiskLevel }) {
  return (
    <Badge className={cn("border capitalize", riskStyles[level])} variant="outline">
      {level}
    </Badge>
  )
}

function ProviderStrip({
  health,
  demo,
}: {
  health: HealthResponse | null
  demo: DemoResponse | null
}) {
  const provider =
    health?.model_provider.effective_provider ??
    demo?.workflow_result.state.llm_provider ??
    "unknown"
  const engine = demo?.extraction_engine
  return (
    <div className="flex flex-wrap items-center gap-2 text-xs">
      <Badge className="border-slate-300 bg-white text-slate-700" variant="outline">
        Provider={provider}
      </Badge>
      {engine ? (
        <Badge className="border-slate-300 bg-white text-slate-700" variant="outline">
          Extraction={engine}
        </Badge>
      ) : null}
    </div>
  )
}

function buildIndexes(workflow?: WorkflowResult) {
  const verifications = new Map(
    workflow?.verification_results.map((item) => [item.commitment_id, item]) ?? []
  )
  const risks = new Map(
    workflow?.risk_assessments.map((item) => [item.commitment_id, item]) ?? []
  )
  const reviews = new Map(
    workflow?.review_decisions.map((item) => [item.commitment_id, item]) ?? []
  )
  const evidenceByCommitment = new Map<string, EvidenceFinding[]>()
  for (const finding of workflow?.evidence_findings ?? []) {
    evidenceByCommitment.set(finding.commitment_id, [
      ...(evidenceByCommitment.get(finding.commitment_id) ?? []),
      finding,
    ])
  }
  const records = new Map(
    workflow?.evidence_repository.map((item) => [item.id, item]) ?? []
  )
  return { verifications, risks, reviews, evidenceByCommitment, records }
}

export default function Home() {
  const [activeView, setActiveView] = useState<ViewKey>("overview")
  const [demo, setDemo] = useState<DemoResponse | null>(null)
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [selectedCommitmentId, setSelectedCommitmentId] = useState<string | null>(null)
  const [search, setSearch] = useState("")
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [reviewActions, setReviewActions] = useState<Record<string, string>>({})
  const [showTranscriptForm, setShowTranscriptForm] = useState(false)
  const [transcriptForm, setTranscriptForm] = useState({
    transcript: "",
    company: "",
    executive: "",
    publication_date: "",
  })

  const workflow = demo?.workflow_result
  const indexes = useMemo(() => buildIndexes(workflow), [workflow])
  const selectedCommitment =
    workflow?.commitments.find((item) => item.id === selectedCommitmentId) ??
    workflow?.commitments[0] ??
    null
  const filteredCommitments = useMemo(() => {
    // The ledger is the issuer's own commitments; survey/third-party market signals are
    // shown separately in the Overview and excluded here.
    const base = (workflow?.commitments ?? []).filter((item) => !item.is_market_signal)
    const query = search.trim().toLowerCase()
    if (!query) return base
    return base.filter((item) => {
      const risk = indexes.risks.get(item.id)
      return [
        item.executive_name,
        item.statement_text,
        item.metric_name,
        item.status,
        risk?.risk_categories.join(" "),
      ]
        .filter(Boolean)
        .join(" ")
        .toLowerCase()
        .includes(query)
    })
  }, [indexes.risks, search, workflow])

  async function loadHealth() {
    const healthResponse = await fetch(`${API_BASE_URL}/health`)
    if (healthResponse.ok) {
      setHealth((await healthResponse.json()) as HealthResponse)
    }
  }

  async function runTranscriptAnalysis() {
    setShowTranscriptForm(false)
    setLoading(true)
    setError(null)
    setDemo(null)
    setActiveView("overview")
    try {
      await loadHealth()
      const response = await fetch(`${API_BASE_URL}/workflow-runs/from-transcript`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(transcriptForm),
      })
      if (!response.ok) {
        let message = `HTTP ${response.status}`
        try {
          const body = (await response.json()) as { detail?: unknown }
          if (body.detail) message = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail)
        } catch {
          // non-JSON error body; keep the status message
        }
        throw new Error(message)
      }
      const payload = (await response.json()) as DemoResponse
      setDemo(payload)
      setSelectedCommitmentId(
        payload.workflow_result.commitments.find(
          (item) => item.status === "contradicted"
        )?.id ?? payload.workflow_result.commitments[0]?.id ?? null
      )
      setActiveView("overview")
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Unknown error")
    } finally {
      setLoading(false)
    }
  }

  function resetView() {
    setDemo(null)
    setHealth(null)
    setSelectedCommitmentId(null)
    setSearch("")
    setError(null)
    setReviewActions({})
    setActiveView("overview")
  }

  function exportJson() {
    if (!demo) return
    const blob = new Blob([JSON.stringify(demo, null, 2)], {
      type: "application/json",
    })
    const href = URL.createObjectURL(blob)
    const link = document.createElement("a")
    link.href = href
    link.download = "commitlens-report.json"
    link.click()
    URL.revokeObjectURL(href)
  }

  const counts = demo?.actual_status_counts
  const marketSignalIds = new Set(
    (workflow?.commitments ?? []).filter((c) => c.is_market_signal).map((c) => c.id)
  )
  const reviewRequired =
    workflow?.review_decisions.filter(
      (item) => item.requires_human_review && !marketSignalIds.has(item.commitment_id)
    ).length ?? 0

  return (
    <main className="min-h-screen bg-slate-100 text-slate-950">
      <div className="flex min-h-screen">
        <aside className="hidden w-72 shrink-0 border-r border-slate-200 bg-slate-950 text-white lg:block print:hidden">
          <div className="border-b border-white/10 p-5">
            <div className="text-xl font-semibold">CommitLens AI</div>
            <p className="mt-2 text-sm leading-5 text-slate-300">
              Executive commitment monitoring for investment research and
              governance review.
            </p>
          </div>
          <nav aria-label="CommitLens pages" className="space-y-1 p-3">
            {views.map((view) => {
              const Icon = view.icon
              return (
                <button
                  aria-current={activeView === view.key ? "page" : undefined}
                  className={cn(
                    "flex w-full items-center gap-3 rounded-md px-3 py-2 text-left text-sm transition",
                    activeView === view.key
                      ? "bg-white text-slate-950"
                      : "text-slate-300 hover:bg-white/10 hover:text-white"
                  )}
                  key={view.key}
                  onClick={() => setActiveView(view.key)}
                  type="button"
                >
                  <Icon className="size-4" />
                  {view.label}
                </button>
              )
            })}
          </nav>
        </aside>

        <section className="flex min-w-0 flex-1 flex-col">
          <header className="sticky top-0 z-20 border-b border-slate-200 bg-white/95 px-4 py-3 backdrop-blur print:static">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <div className="text-sm font-medium text-slate-500">
                  {demo?.company ?? "No transcript loaded"}
                </div>
                <h1 className="text-2xl font-semibold text-slate-950">
                  Executive Overview
                </h1>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <Button
                  className="bg-slate-950 text-white hover:bg-slate-800"
                  disabled={loading}
                  onClick={() => setShowTranscriptForm(true)}
                >
                  {loading ? <Loader2 className="size-4 animate-spin" /> : <FileText className="size-4" />}
                  Analyze Transcript
                </Button>
                <Button disabled={loading} onClick={resetView} variant="outline">
                  <RefreshCcw className="size-4" />
                  Reset
                </Button>
                <Button disabled={!demo} onClick={exportJson} variant="outline">
                  <Download className="size-4" />
                  JSON
                </Button>
                <Button disabled={!demo} onClick={() => window.print()} variant="outline">
                  <Printer className="size-4" />
                  Print
                </Button>
              </div>
            </div>
            <div className="mt-3">
              <ProviderStrip demo={demo} health={health} />
            </div>
            <div className="mt-3 flex gap-2 overflow-x-auto lg:hidden">
              {views.map((view) => (
                <Button
                  aria-pressed={activeView === view.key}
                  key={view.key}
                  onClick={() => setActiveView(view.key)}
                  size="sm"
                  variant={activeView === view.key ? "default" : "outline"}
                >
                  {view.label}
                </Button>
              ))}
            </div>
          </header>

          <div className="flex-1 overflow-auto p-4 lg:p-6 print:overflow-visible print:bg-white print:p-0">
            {loading ? <LoadingState /> : null}
            {error ? <ErrorState message={error} /> : null}
            {!loading && !error && !demo ? (
              <EmptyState onAnalyze={() => setShowTranscriptForm(true)} />
            ) : null}
            {demo?.extraction_engine ? (
              <div className="mb-4 rounded-lg border border-indigo-200 bg-indigo-50 p-4 text-sm text-indigo-900">
                <span className="font-semibold">Transcript analysis.</span>{" "}
                Commitments were extracted from your pasted transcript using{" "}
                <span className="font-mono">{demo.extraction_engine}</span>. Numbers,
                dates, and scores are computed deterministically. With no evidence
                supplied, commitments remain pending or unverifiable.
                {demo.llm_error ? (
                  <div className="mt-2 rounded border border-amber-300 bg-amber-50 p-2 text-amber-900">
                    The language model was unavailable ({demo.llm_error}); the
                    deterministic parser was used instead.
                  </div>
                ) : null}
              </div>
            ) : null}
            {demo && activeView === "overview" ? (
              <OverviewView
                counts={counts}
                demo={demo}
                reviewRequired={reviewRequired}
              />
            ) : null}
            {demo && activeView === "ledger" ? (
              <LedgerView
                commitments={filteredCommitments}
                indexes={indexes}
                search={search}
                selectedCommitmentId={selectedCommitment?.id ?? null}
                setActiveView={setActiveView}
                setSearch={setSearch}
                setSelectedCommitmentId={setSelectedCommitmentId}
              />
            ) : null}
            {demo && activeView === "detail" && selectedCommitment ? (
              <DetailView
                commitment={selectedCommitment}
                indexes={indexes}
                reviewActions={reviewActions}
                setReviewActions={setReviewActions}
                workflow={workflow}
              />
            ) : null}
          </div>
        </section>
      </div>
      {showTranscriptForm ? (
        <TranscriptForm
          form={transcriptForm}
          onCancel={() => setShowTranscriptForm(false)}
          onChange={setTranscriptForm}
          onSubmit={runTranscriptAnalysis}
        />
      ) : null}
    </main>
  )
}

function TranscriptForm({
  form,
  onCancel,
  onChange,
  onSubmit,
}: {
  form: { transcript: string; company: string; executive: string; publication_date: string }
  onCancel: () => void
  onChange: (form: {
    transcript: string
    company: string
    executive: string
    publication_date: string
  }) => void
  onSubmit: () => void
}) {
  const [url, setUrl] = useState("")
  const [fetching, setFetching] = useState(false)
  const [fetchError, setFetchError] = useState<string | null>(null)

  const ready =
    form.transcript.trim().length > 0 &&
    form.company.trim().length > 0 &&
    /^\d{4}-\d{2}-\d{2}$/.test(form.publication_date)

  async function fetchFromUrl() {
    if (!url.trim()) return
    setFetching(true)
    setFetchError(null)
    try {
      const response = await fetch(`${API_BASE_URL}/ingest/url`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url: url.trim() }),
      })
      if (!response.ok) {
        let message = `HTTP ${response.status}`
        try {
          const body = (await response.json()) as { detail?: unknown }
          if (body.detail)
            message = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail)
        } catch {
          // keep status message
        }
        throw new Error(message)
      }
      const data = (await response.json()) as {
        transcript?: string
        company?: string
        executive?: string
        publication_date?: string
      }
      onChange({
        transcript: data.transcript ?? "",
        company: data.company || form.company,
        executive: data.executive || form.executive,
        publication_date: data.publication_date || form.publication_date,
      })
    } catch (caught) {
      setFetchError(caught instanceof Error ? caught.message : "Fetch failed")
    } finally {
      setFetching(false)
    }
  }

  return (
    <div
      aria-label="Analyze a transcript"
      aria-modal="true"
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/50 p-4 print:hidden"
      role="dialog"
    >
      <div className="max-h-[90vh] w-full max-w-2xl overflow-auto rounded-xl border border-slate-200 bg-white p-6 shadow-xl">
        <div className="flex items-start justify-between gap-4">
          <div>
            <h2 className="text-xl font-semibold text-slate-950">Analyze a transcript</h2>
            <p className="mt-1 text-sm text-slate-600">
              Paste an earnings-call or investor-day transcript. CommitLens extracts
              measurable commitments and runs them through the full workflow. Numbers,
              dates, and scores are computed deterministically.
            </p>
          </div>
          <Button onClick={onCancel} size="sm" variant="outline">
            Close
          </Button>
        </div>

        <div className="mt-4 rounded-lg border border-slate-200 bg-slate-50 p-3">
          <label className="text-xs font-medium text-slate-500" htmlFor="tf-url">
            Fetch from URL (optional)
          </label>
          <div className="mt-1 flex gap-2">
            <Input
              id="tf-url"
              onChange={(e) => setUrl(e.target.value)}
              placeholder="YouTube, press release, or article URL"
              value={url}
            />
            <Button disabled={fetching || !url.trim()} onClick={fetchFromUrl} variant="outline">
              {fetching ? <Loader2 className="size-4 animate-spin" /> : <Download className="size-4" />}
              Fetch
            </Button>
          </div>
          {fetchError ? (
            <p className="mt-1 text-xs text-rose-600">{fetchError}</p>
          ) : null}
          <p className="mt-1 text-xs text-slate-500">
            Pulls a YouTube caption track, or extracts a press release / article body
            (JavaScript-rendered pages included), into the form below. Requires the
            server to have <span className="font-mono">ENABLE_URL_INGESTION=1</span>.
            Always review the result before analyzing.
          </p>
        </div>

        <div className="mt-4 grid gap-3 md:grid-cols-3">
          <div className="md:col-span-1">
            <label className="text-xs font-medium text-slate-500" htmlFor="tf-company">
              Company
            </label>
            <Input
              id="tf-company"
              onChange={(e) => onChange({ ...form, company: e.target.value })}
              placeholder="Acme Corp"
              value={form.company}
            />
          </div>
          <div className="md:col-span-1">
            <label className="text-xs font-medium text-slate-500" htmlFor="tf-exec">
              Executive (optional)
            </label>
            <Input
              id="tf-exec"
              onChange={(e) => onChange({ ...form, executive: e.target.value })}
              placeholder="Jane Doe, CEO"
              value={form.executive}
            />
          </div>
          <div className="md:col-span-1">
            <label className="text-xs font-medium text-slate-500" htmlFor="tf-date">
              Publication date
            </label>
            <Input
              id="tf-date"
              onChange={(e) => onChange({ ...form, publication_date: e.target.value })}
              placeholder="2025-02-01"
              value={form.publication_date}
            />
          </div>
        </div>

        <div className="mt-3">
          <label className="text-xs font-medium text-slate-500" htmlFor="tf-transcript">
            Transcript
          </label>
          <textarea
            className="mt-1 h-56 w-full resize-y rounded-md border border-slate-300 bg-white p-3 text-sm text-slate-950 focus:border-slate-500 focus:outline-none"
            id="tf-transcript"
            onChange={(e) => onChange({ ...form, transcript: e.target.value })}
            placeholder={
              "Jane Doe: We expect revenue to grow at least 20% by the end of fiscal 2026.\nJohn Roe: We plan to reduce net debt below $500 million by Q4 2026."
            }
            value={form.transcript}
          />
          <p className="mt-1 text-xs text-slate-500">
            Tip: lines like <span className="font-mono">Name: statement</span> are read as
            speaker turns. Date must be ISO format (YYYY-MM-DD).
          </p>
        </div>

        <div className="mt-4 flex items-center justify-end gap-2">
          <Button onClick={onCancel} variant="outline">
            Cancel
          </Button>
          <Button
            className="bg-slate-950 text-white hover:bg-slate-800"
            disabled={!ready}
            onClick={onSubmit}
          >
            <Play className="size-4" />
            Analyze
          </Button>
        </div>
      </div>
    </div>
  )
}

function OverviewView({
  counts,
  demo,
  reviewRequired,
}: {
  counts: DemoResponse["actual_status_counts"] | undefined
  demo: DemoResponse
  reviewRequired: number
}) {
  const workflow = demo.workflow_result
  // Market signals (survey/third-party statements, e.g. "32% of family offices intend
  // to increase allocations") are not the issuer's own commitments: they are shown in a
  // separate section and excluded from the ledger, counts, score, and web verification.
  const realCommitments = workflow.commitments.filter((c) => !c.is_market_signal)
  const marketSignals = workflow.commitments.filter((c) => c.is_market_signal)
  const rationaleById = new Map(
    workflow.verification_results.map((v) => [v.commitment_id, v.rationale])
  )

  const [webFindings, setWebFindings] = useState<Record<string, WebFinding>>({})
  const [verifying, setVerifying] = useState(false)
  const [verifyError, setVerifyError] = useState<string | null>(null)

  // Commitments are evaluated as of TODAY, not the call date: a 2024 deadline viewed in
  // 2026 is past-due and should be resolved, not left "pending". This is the anchor for
  // both the web verification request and the not-yet-due vs past-due split below.
  const evaluationDate = new Date().toISOString().slice(0, 10)

  // After a web verification pass, the summary header and status tiles should reflect
  // what the web evidence found — not the pre-verification extraction snapshot.
  const webVerifiedCount = Object.keys(webFindings).length
  const webCounts = useMemo(() => {
    if (webVerifiedCount === 0) return null
    const bucket = {
      fulfilled: 0,
      on_track: 0,
      pending: 0,
      contradicted: 0,
      unverifiable: 0,
    }
    for (const commitment of workflow.commitments) {
      if (commitment.is_market_signal) continue
      const status = webToCommitmentStatus(
        webFindings[commitment.id]?.status,
        commitment.deadline,
        evaluationDate,
      )
      if (status === "fulfilled") bucket.fulfilled += 1
      else if (status === "on_track") bucket.on_track += 1
      else if (status === "pending") bucket.pending += 1
      else if (status === "contradicted") bucket.contradicted += 1
      else bucket.unverifiable += 1
    }
    return bucket
  }, [webFindings, workflow.commitments, evaluationDate, webVerifiedCount])
  const displayCounts = webCounts ?? counts

  async function verifyWithWeb() {
    setVerifying(true)
    setVerifyError(null)
    try {
      const body = {
        company: demo.company,
        as_of_date: evaluationDate,
        commitments: realCommitments.map((c) => ({
          id: c.id,
          statement_text: c.statement_text,
          metric_name: c.metric_name,
          target_operator: c.target_operator,
          target_value: c.target_value,
          metric_unit: c.metric_unit,
          deadline: c.deadline,
        })),
      }
      const response = await fetch(`${API_BASE_URL}/commitments/verify-web`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      })
      if (!response.ok) {
        let message = `HTTP ${response.status}`
        try {
          const err = (await response.json()) as { detail?: unknown }
          if (err.detail)
            message = typeof err.detail === "string" ? err.detail : JSON.stringify(err.detail)
        } catch {
          // keep status
        }
        throw new Error(message)
      }
      const data = (await response.json()) as { results: WebFinding[] }
      const map: Record<string, WebFinding> = {}
      for (const finding of data.results) map[finding.commitment_id] = finding
      setWebFindings(map)
    } catch (caught) {
      setVerifyError(caught instanceof Error ? caught.message : "Verification failed")
    } finally {
      setVerifying(false)
    }
  }

  return (
    <div className="space-y-4">
      <div className="grid gap-4 lg:grid-cols-[1.2fr_0.8fr]">
        <Section title="Company Summary">
          <div className="grid gap-4 md:grid-cols-2">
            <div>
              <div className="text-3xl font-semibold text-slate-950">{demo.company}</div>
              <p className="mt-2 text-sm leading-6 text-slate-600">
                {`${realCommitments.length} measurable commitment(s) extracted from your transcript using ${demo.extraction_engine}. Below is what management stated, with the metric, target, and deadline for each.${marketSignals.length ? ` ${marketSignals.length} third-party/survey statement(s) were set aside as market signals (see below).` : ""}`}
              </p>
            </div>
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-4 text-sm">
              <div className="flex items-center justify-between border-b border-slate-200 pb-2">
                <span className="text-slate-500">Run ID</span>
                <span className="font-mono text-xs">{demo.stored_timeline.run_id}</span>
              </div>
              <div className="flex items-center justify-between border-b border-slate-200 py-2">
                <span className="text-slate-500">Commitments</span>
                <span>{realCommitments.length}</span>
              </div>
              {marketSignals.length ? (
                <div className="flex items-center justify-between border-b border-slate-200 pb-2">
                  <span className="text-slate-500">Market signals</span>
                  <span>{marketSignals.length}</span>
                </div>
              ) : null}
              <div className="flex items-center justify-between pt-2">
                <span className="text-slate-500">Evidence searched</span>
                <span>
                  {webVerifiedCount || workflow.evidence_findings.length || "None"}
                </span>
              </div>
            </div>
          </div>
        </Section>

        <Section title="Why there is no reliability score">
          <p className="text-sm leading-6 text-slate-700">
            A reliability score measures whether <em>past</em> commitments were kept.
            It needs commitments whose deadlines have passed <strong>and</strong>{" "}
            confirmed evidence of the outcome.{" "}
            {webVerifiedCount
              ? "Web evidence was searched — each commitment's result is shown as a badge below. The score is a separate aggregate the pasted-transcript flow does not compute; use the per-commitment verdicts as cited leads."
              : "This run extracted commitments from a transcript and searched no evidence, so each one is pending (not yet due) or unverifiable — there is nothing to score yet."}
          </p>
          <p className="mt-3 text-sm leading-6 text-slate-600">
            The value here is the extracted commitment ledger below, verified per
            commitment against web evidence. A single aggregate score is not computed
            for pasted transcripts.
          </p>
        </Section>
      </div>

      <div className="grid grid-cols-2 gap-4 md:grid-cols-3 xl:grid-cols-6">
        <MetricTile
          label="Fulfilled"
          value={displayCounts?.fulfilled ?? 0}
          tone="good"
          hint={statusDescriptions.fulfilled}
        />
        <MetricTile
          label="On track"
          value={displayCounts?.on_track ?? 0}
          tone="good"
          hint={statusDescriptions.on_track}
        />
        <MetricTile
          label="Pending"
          value={displayCounts?.pending ?? 0}
          tone="warn"
          hint={statusDescriptions.pending}
        />
        <MetricTile
          label="Contradicted"
          value={displayCounts?.contradicted ?? 0}
          tone="bad"
          hint={statusDescriptions.contradicted}
        />
        <MetricTile
          label="Review Required"
          value={reviewRequired}
          tone={reviewRequired ? "warn" : "good"}
          hint="These commitments are flagged for a human to double-check. Web findings are model-judged leads, so a person should confirm them before relying on the verdict."
        />
        <MetricTile
          label="Unverifiable"
          value={displayCounts?.unverifiable ?? 0}
          hint={statusDescriptions.unverifiable}
        />
      </div>

      <Section title="Extracted Commitments — what management stated">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-cyan-200 bg-cyan-50 p-3">
            <p className="text-xs text-cyan-900">
              Search the web for evidence of each commitment&rsquo;s actual outcome.
              Free web search + model judgment; numeric checks are deterministic and
              every finding shows its source. Rough — treat as cited leads to verify.
            </p>
            <Button
              className="bg-slate-950 text-white hover:bg-slate-800"
              disabled={verifying}
              onClick={verifyWithWeb}
              size="sm"
            >
              {verifying ? <Loader2 className="size-4 animate-spin" /> : <Archive className="size-4" />}
              {verifying ? "Searching…" : "Verify with web evidence"}
            </Button>
          </div>
          {verifyError ? (
            <p className="mb-3 rounded border border-rose-200 bg-rose-50 p-2 text-xs text-rose-700">
              {verifyError}
            </p>
          ) : null}
          <div className="space-y-3">
            {realCommitments.map((commitment) => {
              const finding = webFindings[commitment.id]
              return (
                <div
                  className="rounded-lg border border-slate-200 bg-white p-4"
                  key={commitment.id}
                >
                  <div className="flex flex-wrap items-start justify-between gap-2">
                    <p className="max-w-3xl text-sm leading-6 text-slate-900">
                      &ldquo;{commitment.statement_text}&rdquo;
                    </p>
                    <StatusBadge
                      status={
                        finding
                          ? webToCommitmentStatus(
                              finding.status,
                              commitment.deadline,
                              evaluationDate,
                            )
                          : commitment.status
                      }
                    />
                  </div>
                  <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-slate-600">
                    <span>
                      <span className="text-slate-400">Who:</span> {commitment.executive_name}
                    </span>
                    <span>
                      <span className="text-slate-400">Metric:</span>{" "}
                      {commitment.metric_name} {commitment.target_operator}{" "}
                      {formatValue(commitment.target_value, commitment.metric_unit)}
                    </span>
                    <span>
                      <span className="text-slate-400">Deadline:</span>{" "}
                      {commitment.deadline ?? "not stated"}
                    </span>
                  </div>
                  {finding ? (
                    <div className="mt-3 rounded-md border border-slate-200 bg-slate-50 p-3">
                      <div className="flex flex-wrap items-center gap-2">
                        <Badge
                          className={cn("border", webStatusStyle[finding.status] ?? "border-slate-300 bg-white text-slate-700")}
                          variant="outline"
                        >
                          {webStatusLabel[finding.status] ?? finding.status}
                        </Badge>
                        {finding.reported_value ? (
                          <span className="text-xs text-slate-700">
                            Found: {finding.reported_value}
                            {finding.reported_unit ? ` ${finding.reported_unit}` : ""}
                            {finding.period ? ` (${finding.period})` : ""}
                          </span>
                        ) : null}
                      </div>
                      {finding.quote ? (
                        <p className="mt-2 text-xs italic leading-5 text-slate-700">
                          &ldquo;{finding.quote}&rdquo;
                        </p>
                      ) : null}
                      {finding.source?.url ? (
                        <a
                          className="mt-1 inline-block break-all text-xs text-cyan-700 underline"
                          href={finding.source.url}
                          rel="noreferrer"
                          target="_blank"
                        >
                          {finding.source.tier === "authoritative" ? "✓ " : ""}
                          {finding.source.url}
                        </a>
                      ) : null}
                    </div>
                  ) : rationaleById.get(commitment.id) ? (
                    <p className="mt-2 border-t border-slate-100 pt-2 text-xs text-slate-500">
                      {rationaleById.get(commitment.id)}
                    </p>
                  ) : null}
                </div>
              )
            })}
            {realCommitments.length === 0 ? (
              <div className="rounded-lg border border-dashed border-slate-300 p-6 text-sm text-slate-600">
                No measurable commitments the company made about itself were found. Any
                extracted statements were survey/third-party findings, shown below as
                market signals.
              </div>
            ) : null}
          </div>
        </Section>

      {marketSignals.length ? (
        <Section title="Market Signals — survey / third-party statements (not commitments)">
          <p className="mb-3 rounded-lg border border-violet-200 bg-violet-50 p-3 text-xs text-violet-900">
            These statements report what a third party (survey respondents, clients,
            investors, the broader market) intends or expects — not a promise the company
            made about its own future. They are <strong>not scored or verified</strong> as
            commitments, and are kept here as context only.
          </p>
          <div className="space-y-3">
            {marketSignals.map((signal) => (
              <div
                className="rounded-lg border border-slate-200 bg-white p-4"
                key={signal.id}
              >
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <p className="max-w-3xl text-sm leading-6 text-slate-900">
                    &ldquo;{signal.statement_text}&rdquo;
                  </p>
                  <Badge
                    className="border-violet-200 bg-violet-50 text-violet-800"
                    variant="outline"
                  >
                    Market signal
                  </Badge>
                </div>
                <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-slate-600">
                  <span>
                    <span className="text-slate-400">Reported metric:</span>{" "}
                    {signal.metric_name} {signal.target_operator}{" "}
                    {formatValue(signal.target_value, signal.metric_unit)}
                  </span>
                  <span>
                    <span className="text-slate-400">Timeframe:</span>{" "}
                    {signal.deadline ?? "not stated"}
                  </span>
                </div>
              </div>
            ))}
          </div>
        </Section>
      ) : null}
    </div>
  )
}

function LedgerView({
  commitments,
  indexes,
  search,
  selectedCommitmentId,
  setActiveView,
  setSearch,
  setSelectedCommitmentId,
}: {
  commitments: Commitment[]
  indexes: ReturnType<typeof buildIndexes>
  search: string
  selectedCommitmentId: string | null
  setActiveView: (view: ViewKey) => void
  setSearch: (value: string) => void
  setSelectedCommitmentId: (id: string) => void
}) {
  return (
    <Section
      action={
        <label className="relative w-full max-w-sm">
          <span className="sr-only">Search commitments</span>
          <Search className="pointer-events-none absolute left-3 top-2.5 size-4 text-slate-400" />
          <Input
            className="pl-9"
            onChange={(event) => setSearch(event.target.value)}
            placeholder="Search executive, metric, status, risk"
            value={search}
          />
        </label>
      }
      title="Commitment Ledger"
    >
      {commitments.length === 0 ? (
        <div className="rounded-lg border border-dashed border-slate-300 p-8 text-center text-sm text-slate-500">
          No commitments match the current search.
        </div>
      ) : (
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Executive</TableHead>
              <TableHead>Commitment</TableHead>
              <TableHead>Metric</TableHead>
              <TableHead>Target</TableHead>
              <TableHead>Deadline</TableHead>
              <TableHead>Status</TableHead>
              <TableHead>Confidence</TableHead>
              <TableHead>Risk</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {commitments.map((commitment) => {
              const verification = indexes.verifications.get(commitment.id)
              const risk = indexes.risks.get(commitment.id)
              return (
                <TableRow
                  className={cn(
                    "cursor-pointer",
                    selectedCommitmentId === commitment.id ? "bg-cyan-50" : ""
                  )}
                  key={commitment.id}
                  onClick={() => {
                    setSelectedCommitmentId(commitment.id)
                    setActiveView("detail")
                  }}
                >
                  <TableCell className="font-medium">{commitment.executive_name}</TableCell>
                  <TableCell className="max-w-md whitespace-normal">
                    {commitment.normalized_commitment}
                  </TableCell>
                  <TableCell className="capitalize">{formatMetricName(commitment.metric_name)}</TableCell>
                  <TableCell>
                    {commitment.target_operator}{" "}
                    {formatValue(commitment.target_value, commitment.metric_unit)}
                  </TableCell>
                  <TableCell>{formatDate(commitment.deadline)}</TableCell>
                  <TableCell><StatusBadge status={commitment.status} /></TableCell>
                  <TableCell>
                    {verification
                      ? `${Math.round(verification.confidence * 100)}% ${confidenceLabel(verification.confidence)}`
                      : "Missing"}
                  </TableCell>
                  <TableCell>
                    {risk ? <RiskBadge level={risk.risk_level} /> : "Not assessed"}
                  </TableCell>
                </TableRow>
              )
            })}
          </TableBody>
        </Table>
      )}
    </Section>
  )
}

function DetailView({
  commitment,
  indexes,
  reviewActions,
  setReviewActions,
  workflow,
}: {
  commitment: Commitment
  indexes: ReturnType<typeof buildIndexes>
  reviewActions: Record<string, string>
  setReviewActions: Dispatch<SetStateAction<Record<string, string>>>
  workflow: WorkflowResult | undefined
}) {
  const verification = indexes.verifications.get(commitment.id)
  const risk = indexes.risks.get(commitment.id)
  const review = indexes.reviews.get(commitment.id)
  const findings = indexes.evidenceByCommitment.get(commitment.id) ?? []
  const checks = workflow?.verification_results.find(
    (item) => item.commitment_id === commitment.id
  )?.deterministic_check_ids ?? []
  return (
    <div className="grid gap-4 xl:grid-cols-[1fr_360px]">
      <div className="space-y-4">
        <Section title="Original Statement">
          <blockquote className="border-l-4 border-cyan-700 pl-4 text-lg leading-8 text-slate-800">
            {commitment.statement_text}
          </blockquote>
        </Section>
        <Section title="Extracted Structured Commitment">
          <dl className="grid gap-3 text-sm md:grid-cols-2">
            <KeyValue label="Executive" value={commitment.executive_name} />
            <KeyValue label="Metric" value={formatMetricName(commitment.metric_name)} />
            <KeyValue label="Target" value={`${commitment.target_operator} ${formatValue(commitment.target_value, commitment.metric_unit)}`} />
            <KeyValue label="Baseline" value={formatValue(commitment.baseline_value, commitment.metric_unit)} />
            <KeyValue label="Deadline" value={formatDate(commitment.deadline)} />
            <KeyValue label="Scope" value={commitment.scope ?? "Not specified"} />
          </dl>
        </Section>
        <Section title="Evidence Timeline">
          {findings.length ? (
            <ol className="space-y-3">
              {findings.map((finding) => {
                const record = indexes.records.get(finding.evidence_source_id)
                return (
                  <li className="rounded-lg border border-slate-200 bg-slate-50 p-3" key={finding.id}>
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-medium text-slate-950">{formatDate(finding.evidence_date)}</span>
                      <StatusBadge status={finding.supports_status} />
                      <Badge className="border-slate-300 bg-white text-slate-700" variant="outline">
                        Quality {Math.round(finding.source_quality_score * 100)}%
                      </Badge>
                    </div>
                    <p className="mt-2 text-sm leading-6 text-slate-700">{finding.finding_text}</p>
                    <div className="mt-2 font-mono text-xs text-slate-500">
                      {record?.local_path ?? finding.citation}
                    </div>
                  </li>
                )
              })}
            </ol>
          ) : (
            <div className="rounded-lg border border-dashed border-slate-300 p-6 text-sm text-slate-500">
              No matching local evidence record was found for this metric.
            </div>
          )}
        </Section>
      </div>

      <div className="space-y-4">
        <Section title="Numeric Comparison">
          <div className="space-y-3 text-sm">
            <KeyValue label="Target" value={`${commitment.target_operator} ${formatValue(commitment.target_value, commitment.metric_unit)}`} />
            <KeyValue
              label="Observed"
              value={formatValue(findings[0]?.extracted_value ?? null, findings[0]?.extracted_unit ?? commitment.metric_unit)}
            />
            <KeyValue label="Status" value={commitment.status ? statusLabels[commitment.status] : "Unknown"} />
            <KeyValue
              label="Confidence"
              value={verification ? `${Math.round(verification.confidence * 100)}% ${confidenceLabel(verification.confidence)}` : "Missing"}
            />
          </div>
        </Section>
        <Section title="Agent Reasoning Summary">
          <p className="text-sm leading-6 text-slate-700">
            {verification?.rationale ?? "No verification result is available."}
          </p>
          {risk ? (
            <p className="mt-3 text-sm leading-6 text-slate-700">{risk.rationale}</p>
          ) : null}
          <div className="mt-3 text-xs text-slate-500">
            Deterministic check ids: {checks.length ? checks.join(", ") : "none"}
          </div>
        </Section>
        <Section title="Source Citations">
          <ul className="space-y-2 text-sm">
            {findings.length ? (
              findings.map((finding) => (
                <li className="rounded border border-slate-200 bg-white p-2 font-mono text-xs" key={finding.id}>
                  {finding.citation}
                </li>
              ))
            ) : (
              <li className="text-slate-500">No citation available.</li>
            )}
          </ul>
        </Section>
        <Section title="Review Controls">
          {review?.requires_human_review ? (
            <div className="space-y-3">
              <div className="rounded-lg border border-amber-200 bg-amber-50 p-3 text-sm text-amber-900">
                Review required: {review.reasons.join("; ")}
              </div>
              <div className="grid grid-cols-1 gap-2">
                {["Approve", "Reject", "Request more evidence"].map((action) => (
                  <Button
                    key={action}
                    onClick={() =>
                      setReviewActions((current) => ({
                        ...current,
                        [commitment.id]: action,
                      }))
                    }
                    variant={reviewActions[commitment.id] === action ? "default" : "outline"}
                  >
                    {action}
                  </Button>
                ))}
              </div>
            </div>
          ) : (
            <div className="flex items-center gap-2 text-sm text-emerald-800">
              <CheckCircle2 className="size-4" />
              No human review checkpoint is currently required.
            </div>
          )}
        </Section>
      </div>
    </div>
  )
}

function KeyValue({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
      <dt className="text-xs font-medium uppercase text-slate-500">{label}</dt>
      <dd className="mt-1 text-sm font-medium text-slate-950">{value}</dd>
    </div>
  )
}

