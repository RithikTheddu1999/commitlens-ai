from datetime import datetime
from typing import Literal

from pydantic import BaseModel

# Governance review actions an analyst can take on a commitment. Kept as a
# module-level Literal so the API request schema and any consumer share one source.
ReviewActionType = Literal["approved", "rejected", "more_evidence_requested"]


# --- 1. Organization ---
class OrganizationCreate(BaseModel):
    name: str
    url: str = ""
    logo_url: str | None = None

class OrganizationUpdate(BaseModel):
    name: str | None = None
    url: str | None = None
    logo_url: str | None = None

class Organization(BaseModel):
    id: int
    name: str
    url: str
    logo_url: str | None = None

# --- 2. People ---
class PersonCreate(BaseModel):
    name: str
    organization: str
    role: str | None = None

class PersonUpdate(BaseModel):
    name: str | None = None
    organization: str | None = None
    role: str | None = None

class Person(BaseModel):
    name: str
    position: str | None = None
    id: str
    organization: Organization

# --- 3. Video ---
class VideoCreate(BaseModel):
    video_id: str
    video_path: str
    title: str
    description: str | None = None
    video_url: str
    time: datetime

class VideoUpdate(BaseModel):
    video_path: str | None = None
    title: str | None = None
    description: str | None = None
    video_url: str | None = None
    time: datetime | None = None

class Video(BaseModel):
    video_id: str
    video_path: str
    title: str
    description: str | None = None
    video_url: str
    time: datetime

# --- 4. Proposition ---
class PropositionCreate(BaseModel):
    speaker_id: str
    statement: str
    verify_at: datetime
    video_id: str

class PropositionUpdate(BaseModel):
    speaker_id: str | None = None
    statement: str | None = None
    verify_at: datetime | None = None
    video_id: str | None = None
    verdict: str | None = None
    verdictReasoning: str | None = None
    verifiedAt: datetime | None = None
    commitmentStatus: str | None = None
    commitmentReliabilityScore: float | None = None
    scoreReasoning: str | None = None

class Proposition(BaseModel):
    id: int
    speaker: Person
    statement: str
    verifyAt: datetime
    video: Video
    commitmentStatus: str | None = None
    commitmentReliabilityScore: float | None = None
    scoreReasoning: str | None = None
    verdictReasoning: str | None = None
    verifiedAt: datetime | None = None


# --- 5. Stats ---
class CommitmentStatusCounts(BaseModel):
    fulfilled: int = 0
    partially_fulfilled: int = 0
    contradicted: int = 0
    pending: int = 0
    ambiguous: int = 0
    unverifiable: int = 0


class CommitmentReliabilityScoreSummary(BaseModel):
    commitmentReliabilityScore: float | None = None
    confidenceBand: str
    sampleSize: int
    minimumSampleSize: int
    insufficientEvidence: bool
    formulaVersion: str
    componentBreakdown: dict[str, float | int | None]
    explanations: list[str]

class OverallStats(BaseModel):
    total: int
    assessed: int
    statusCounts: CommitmentStatusCounts
    commitmentReliabilityScore: float | None = None
    confidenceBand: str = "none"
    score: CommitmentReliabilityScoreSummary

class PersonStats(BaseModel):
    person: Person
    total: int
    statusCounts: CommitmentStatusCounts
    commitmentReliabilityScore: float | None = None
    confidenceBand: str = "none"
    score: CommitmentReliabilityScoreSummary

class OrganizationStats(BaseModel):
    organization: Organization
    total: int
    statusCounts: CommitmentStatusCounts
    commitmentReliabilityScore: float | None = None
    confidenceBand: str = "none"
    score: CommitmentReliabilityScoreSummary

class VideoStats(BaseModel):
    video: Video
    total: int
    statusCounts: CommitmentStatusCounts
    commitmentReliabilityScore: float | None = None
    confidenceBand: str = "none"
    score: CommitmentReliabilityScoreSummary

class LeaderboardEntry(BaseModel):
    person: Person
    commitmentReliabilityScore: float | None = None
    confidenceBand: str = "none"
    total: int
    fulfilledCount: int
    partiallyFulfilledCount: int
    contradictedCount: int
    sampleSize: int
    explanations: list[str]


class RunningAvgPoint(BaseModel):
    date: str                       # ISO date string (YYYY-MM-DD)
    commitmentReliabilityScore: float | None = None
    confidenceBand: str = "none"
    cumulativeFulfilled: int
    cumulativeAssessed: int


class OrgRunningAverage(BaseModel):
    organization: Organization
    currentCommitmentReliabilityScore: float | None = None
    confidenceBand: str = "none"
    series: list[RunningAvgPoint]   # chronological running average points


class TopOrgsRunningAvgResponse(BaseModel):
    topN: int
    organizations: list[OrgRunningAverage]


# --- URL ingestion (opt-in) ---
class UrlIngestRequest(BaseModel):
    url: str


# --- Web evidence verification (opt-in) ---
class CommitmentToVerify(BaseModel):
    id: str
    statement_text: str
    metric_name: str
    target_operator: str
    target_value: str | float | int | None = None
    metric_unit: str | None = None
    deadline: str | None = None


class WebVerifyRequest(BaseModel):
    company: str
    as_of_date: str | None = None
    commitments: list[CommitmentToVerify]


# --- Transcript intake (automated extraction) ---
class TranscriptIntakeRequest(BaseModel):
    transcript: str
    company: str
    executive: str = ""  # optional; defaults to a company-level attribution when blank
    publication_date: str  # ISO date (YYYY-MM-DD); anchors relative deadlines
    as_of_date: str | None = None  # ISO date to evaluate against; defaults to today
    title: str | None = None
    ticker: str | None = None


# --- Governance: persisted human review actions ---
class ReviewActionCreate(BaseModel):
    commitment_id: str
    action: ReviewActionType
    analyst: str
    reason: str | None = None


class ReviewAction(BaseModel):
    id: str
    run_id: str
    commitment_id: str
    action: ReviewActionType
    analyst: str
    reason: str | None = None
    report_version: int
    created_at: datetime
