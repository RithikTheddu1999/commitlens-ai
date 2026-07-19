"""Deterministic extraction of measurable commitments from raw transcript text.

This is the model-free extraction engine for CommitLens AI. It reads arbitrary
transcript passages and produces commitment "hint" dictionaries in the exact shape
the CommitmentExtractionAgent consumes, so a pasted transcript can flow through the
same deterministic verification/scoring/report pipeline as the curated demo case.

Design rules (aligned with the project constraints):
- No LLM and no network. Pure Python rules over text.
- All numbers and dates are parsed deterministically here; downstream math stays
  deterministic too.
- It never infers intent, sentiment, or behavioral signals. It only detects that a
  sentence states a measurable target with a metric, a value, and (ideally) a
  deadline.

An optional LLM provider (Ollama/Groq) can later produce richer candidates; this
parser remains the always-works default and the validation floor.
"""

from __future__ import annotations

import os
import re
from datetime import date
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from llm_providers import LLMProvider


class LLMExtractionError(RuntimeError):
    """Raised when an LLM provider fails to return usable commitment structure."""

# --- Vocabulary -------------------------------------------------------------

# Verbs/phrases that signal a forward-looking commitment rather than a past fact.
_COMMITMENT_CUES = (
    "expect",
    "target",
    "aim",
    "plan",
    "intend",
    "commit",
    "guidance",
    "guide",
    "forecast",
    "project",
    "anticipate",
    "will",
    "expects",
    "targets",
    "aims",
    "plans",
    "intends",
    "commits",
    "on track to",
    "we should",
    "we will",
    "we expect",
    "we aim",
    "we plan",
    "we target",
    "goal of",
    "our goal",
)

# Known financial/operational metric keywords mapped to a canonical metric name.
_METRIC_KEYWORDS = {
    "revenue": "revenue",
    "sales": "revenue",
    "top line": "revenue",
    "gross margin": "gross_margin",
    "operating margin": "operating_margin",
    "margin": "margin",
    "eps": "eps",
    "earnings per share": "eps",
    "free cash flow": "free_cash_flow",
    "cash flow": "cash_flow",
    "net debt": "net_debt",
    "debt": "debt",
    "leverage": "leverage_ratio",
    "stores": "store_count",
    "locations": "store_count",
    "headcount": "headcount",
    "employees": "headcount",
    "customers": "customer_count",
    "subscribers": "subscriber_count",
    "market share": "market_share",
    "capex": "capex",
    "capital expenditure": "capex",
    "operating expenses": "operating_expenses",
    "ebitda": "ebitda",
    "backlog": "backlog",
    "churn": "churn_rate",
}

# Words that indicate the target is an upper bound / reduction.
_DECREASE_WORDS = ("reduce", "cut", "lower", "decrease", "below", "under", "less than", "down to")
# Words that indicate a lower bound / growth.
_INCREASE_WORDS = ("grow", "increase", "raise", "expand", "at least", "above", "over", "up to", "reach", "exceed")

# Magnitude words. These are scale multipliers, never units of measure. A model that
# returns "million"/"billion" as ``metric_unit`` produces nonsense like
# "375000000 million" (the scale is already folded into the value), so they are
# stripped from the unit slot.
_SCALE_WORDS = frozenset({"billion", "bn", "million", "mn", "thousand", "k", "trillion", "tn"})
# Placeholder metric names a model emits for qualitative sentences with no real metric.
_GENERIC_METRICS = frozenset({"", "unknown", "none", "n/a", "na", "metric", "value"})


def _sanitize_unit(unit: str | None) -> str | None:
    """Drop scale words from the unit slot; they are multipliers, not units.

    Handles multi-word units too: "million dollars" -> "dollars", "billion" -> "".
    """
    if not unit:
        return unit
    kept = [word for word in unit.strip().split() if word.lower() not in _SCALE_WORDS]
    return " ".join(kept)


# Phrases that mark a statement as a report of ALREADY-achieved results or current
# holdings rather than a forward-looking promise. A commitment monitor should track
# what management SAYS IT WILL DO, not restate results it already reported.
_REPORTED_CUES = (
    "we generated",
    "we delivered",
    "we reported",
    "we posted",
    "we achieved",
    "we produced",
    "we ended",
    "we entered",
    "we grew",
    "we saw",
    "we had",
    "this delivered",
    "closed above",
    "closed at",
    "record net inflows",
    "record first half",
    "over the last 12 months",
    "over the last twelve months",
    "trailing 12",
    "trailing twelve",
    "today we have",
    "we have over",
    "we manage",
    "we're the number one",
    "we are the number one",
)
# Forward-looking phrasing that keeps a statement in scope even if it mentions a figure.
_FORWARD_CUES_STRICT = (
    "expect",
    "anticipate",
    "targeting",
    "we target",
    "we plan",
    "plan to",
    "we will",
    "we aim",
    "guidance",
    "we intend",
    "on track to",
    "continue to expect",
    "still anticipate",
    "goal of",
    "outlined our growth plan",
    "we're targeting",
    "we are targeting",
)


def _looks_reported(statement: str) -> bool:
    """True if the statement reads as an already-reported result / current status.

    Conservative: only fires when a past-report phrase is present AND no forward-looking
    cue is, so genuine guidance ("we still anticipate repurchasing …") is kept.
    """
    text = statement.lower()
    has_reported = any(cue in text for cue in _REPORTED_CUES)
    has_forward = any(cue in text for cue in _FORWARD_CUES_STRICT)
    return has_reported and not has_forward


# A statement is a "market signal", not a company commitment, when its subject is a
# THIRD PARTY (survey respondents, clients, investors, the market) intending/expecting
# something — e.g. "32% of family offices intend to increase allocations". These are kept
# but flagged so the UI shows them separately and never scores/verifies them as the
# issuer's own commitments.
_MARKET_SIGNAL = re.compile(
    r"\b(?:respondents?|surveyed|participants?|family\s+offices?|clients?|customers?|"
    r"consumers?|investors?|advisors?|advisers?|shareholders?|policyholders?|"
    r"portfolio\s+managers?|allocators?|peers|analysts?|economists?)\b"
    r"[^.]*?\b(?:intend|intends|intending|plan|plans|planning|expect|expects|"
    r"anticipate|anticipates|say|says|said|report|reported|believe|believes|"
    r"want|wants|forecast|predict|predicts|are\s+looking|are\s+planning|"
    r"are\s+expected|will\s+increase|will\s+reduce)\b",
    re.IGNORECASE,
)


def looks_like_market_signal(statement: str) -> bool:
    """True when the statement reports a third-party/survey intention rather than a
    commitment the issuer makes about itself. Never fires on a first-person ("we will
    …") company commitment because it keys on an explicit third-party subject.
    """
    return bool(_MARKET_SIGNAL.search(statement or ""))


def is_meaningful_commitment(hint: dict) -> bool:
    """True only for hints that are a genuinely measurable commitment.

    Requires a real numeric target AND either a named metric or a real unit
    (percent / currency). This drops the qualitative fluff a model sometimes emits
    as ``unknown >= 0`` (e.g. "we plan to change that") while keeping real targets
    whose metric the model failed to name but whose number and unit are concrete
    (e.g. a "$25 billion" raise).
    """
    target = hint.get("target_value")
    if target in (None, "", "0", "0.0", 0):
        return False
    metric = (hint.get("metric_name") or "").strip().lower()
    unit = (hint.get("metric_unit") or "").strip().lower()
    has_metric = metric not in _GENERIC_METRICS
    has_real_unit = unit in ("%", "bps", "usd", "currency")
    return has_metric or has_real_unit

_MONTH_END = {1: 31, 2: 28, 3: 31, 4: 30, 5: 31, 6: 30, 7: 31, 8: 31, 9: 30, 10: 31, 11: 30, 12: 31}
_QUARTER_END = {1: (3, 31), 2: (6, 30), 3: (9, 30), 4: (12, 31)}

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_NUMBER = re.compile(
    r"(?P<currency>[$€£])?\s*(?P<value>\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)\s*"
    r"(?P<scale>billion|million|thousand|bn|mn|k)?\s*(?P<percent>%|percent|percentage points|basis points|bps)?",
    re.IGNORECASE,
)


def _clean_number(value: str) -> str:
    return value.replace(",", "")


def _apply_scale(value: float, scale: str | None) -> float:
    if not scale:
        return value
    scale = scale.lower()
    if scale in ("billion", "bn"):
        return value * 1_000_000_000
    if scale in ("million", "mn"):
        return value * 1_000_000
    if scale in ("thousand", "k"):
        return value * 1_000
    return value


def _resolve_deadline(sentence: str, reference: date) -> tuple[str | None, str]:
    """Return (ISO date string or None, deadline_type) parsed from timeframe phrases."""
    text = sentence.lower()

    # Explicit quarter + year, e.g. "Q4 2026" or "fourth quarter of 2026".
    q_match = re.search(r"\bq([1-4])\s*(?:of\s*)?(?:fy\s*)?(20\d{2})\b", text)
    if q_match:
        q = int(q_match.group(1))
        year = int(q_match.group(2))
        month, day = _QUARTER_END[q]
        return date(year, month, day).isoformat(), "explicit"

    words_q = re.search(r"\b(first|second|third|fourth)\s+quarter\b.*?(20\d{2})", text)
    if words_q:
        q = {"first": 1, "second": 2, "third": 3, "fourth": 4}[words_q.group(1)]
        year = int(words_q.group(2))
        month, day = _QUARTER_END[q]
        return date(year, month, day).isoformat(), "explicit"

    # "by (the end of) fiscal/FY 2026" or "by end of 2026" or "in 2026" or "by 2026".
    year_match = re.search(r"\b(?:by|in|during|through|end of|fiscal|fy)\s+(?:the\s+end\s+of\s+)?(?:fiscal\s+|fy\s+)?(20\d{2})\b", text)
    if year_match:
        year = int(year_match.group(1))
        return date(year, 12, 31).isoformat(), "explicit"

    # Relative: "next year", "this year", "by year end", "balance/rest of the year".
    if "next year" in text:
        return date(reference.year + 1, 12, 31).isoformat(), "inferred"
    if (
        "this year" in text
        or "year end" in text
        or "end of the year" in text
        or "balance of the year" in text
        or "remainder of the year" in text
        or "rest of the year" in text
        or "for the balance of" in text
        or "for the remainder of" in text
    ):
        return date(reference.year, 12, 31).isoformat(), "inferred"

    # "within N quarters / months".
    rel = re.search(r"within\s+(\d+)\s+(quarter|month|year)s?", text)
    if rel:
        n = int(rel.group(1))
        unit = rel.group(2)
        if unit == "year":
            return date(reference.year + n, 12, 31).isoformat(), "inferred"
        months = n * 3 if unit == "quarter" else n
        month = reference.month + months
        year = reference.year + (month - 1) // 12
        month = ((month - 1) % 12) + 1
        return date(year, month, _MONTH_END[month]).isoformat(), "inferred"

    # Fallback: a bare future year mentioned in the statement ("remainder of 2026",
    # "our 2030 plan"). Only accept years at/after the reference year so past-year
    # references (e.g. "2025 investor day") are not treated as deadlines.
    future_years = [
        int(year)
        for year in re.findall(r"\b(20\d{2})\b", text)
        if int(year) >= reference.year
    ]
    if future_years:
        return date(min(future_years), 12, 31).isoformat(), "inferred"

    return None, "none"


def _detect_metric(sentence: str) -> str | None:
    text = sentence.lower()
    # Prefer multi-word matches first for specificity.
    for keyword in sorted(_METRIC_KEYWORDS, key=len, reverse=True):
        if keyword in text:
            return _METRIC_KEYWORDS[keyword]
    return None


def _detect_operator(sentence: str, is_percent: bool) -> str:
    text = sentence.lower()
    if re.search(r"\bbetween\b.*\band\b", text):
        return "range"
    if any(word in text for word in ("open", "launch", "complete", "deliver", "roll out")) and not is_percent:
        return "complete_by"
    if any(word in text for word in _DECREASE_WORDS):
        return "<="
    if "at least" in text or "no less than" in text:
        return ">="
    if any(word in text for word in _INCREASE_WORDS):
        return ">="
    if "approximately" in text or "around" in text or "about" in text:
        return "="
    return ">="


def _first_number(sentence: str) -> tuple[str | None, str | None]:
    """Return (target_value_str, unit) for the first meaningful number in the sentence."""
    for match in _NUMBER.finditer(sentence):
        raw = match.group("value")
        if raw is None:
            continue
        # Skip bare years (e.g. 2026) so they are not read as targets.
        if re.fullmatch(r"20\d{2}", raw):
            continue
        value = _apply_scale(float(_clean_number(raw)), match.group("scale"))
        percent = match.group("percent")
        currency = match.group("currency")
        if percent:
            unit = "bps" if "basis" in percent.lower() or percent.lower() == "bps" else "%"
        elif currency:
            unit = "USD" if currency == "$" else "currency"
        elif match.group("scale"):
            unit = "count"
        else:
            unit = "count"
        # Format without unnecessary decimals.
        value_str = str(int(value)) if value.is_integer() else str(value)
        return value_str, unit
    return None, None


def extract_commitment_hints(
    passages: list[dict],
    reference_date: date,
) -> list[dict]:
    """Extract commitment hint dicts from transcript passages.

    Each passage is a dict with at least ``id`` and ``text`` (optionally
    ``speaker_name``). The returned dicts match the fields the
    CommitmentExtractionAgent expects.
    """
    hints: list[dict] = []
    counter = 0
    for passage in passages:
        text = passage.get("text", "")
        speaker = passage.get("speaker_name")
        for sentence in _SENTENCE_SPLIT.split(text):
            sentence = sentence.strip()
            if not sentence:
                continue
            lower = sentence.lower()
            has_cue = any(cue in lower for cue in _COMMITMENT_CUES)
            if not has_cue:
                continue
            # Skip already-reported results / current-status statements; a monitor
            # tracks forward promises, not restated outcomes.
            if _looks_reported(sentence):
                continue

            target_value, unit = _first_number(sentence)
            deadline, deadline_type = _resolve_deadline(sentence, reference_date)
            metric = _detect_metric(sentence)
            is_percent = unit in ("%", "bps")

            counter += 1
            hint_id = f"parsed_{passage['id']}_{counter}"

            # Measurable requires a concrete numeric target. A metric or deadline
            # strengthens confidence but a bare number with a cue still qualifies.
            measurable = target_value is not None
            non_measurable_reason = None
            if not measurable:
                non_measurable_reason = "No numeric target detected in the statement."

            # Confidence is a transparent signal count, not a validated probability.
            signals = sum(
                bool(x) for x in (target_value, deadline, metric, has_cue)
            )
            confidence = round(min(0.95, 0.4 + 0.15 * signals), 2)

            hints.append(
                {
                    "id": hint_id,
                    "passage_id": passage["id"],
                    "speaker_name": speaker,
                    "statement_text": sentence,
                    "normalized_commitment": sentence,
                    "metric_name": metric,
                    "metric_unit": unit,
                    "target_operator": _detect_operator(sentence, is_percent)
                    if measurable
                    else "unknown",
                    "target_value": target_value,
                    "baseline_value": None,
                    "deadline": deadline,
                    "deadline_type": deadline_type,
                    "scope": None,
                    "measurable": measurable,
                    "partial_credit_allowed": is_percent,
                    "non_measurable_reason": non_measurable_reason,
                    "extraction_confidence": confidence,
                    "is_market_signal": looks_like_market_signal(sentence),
                }
            )
    return hints


# --- Optional LLM-assisted extraction (Ollama / Groq) ----------------------

_DIRECTION_OPERATOR = {
    "increase": ">=",
    "grow": ">=",
    "at_least": ">=",
    "decrease": "<=",
    "reduce": "<=",
    "below": "<=",
    "approximate": "=",
    "about": "=",
    "complete": "complete_by",
    "deliver": "complete_by",
    "range": "range",
}

_LLM_EXTRACTION_SCHEMA = {
    "type": "object",
    "properties": {"commitments": {"type": "array"}},
    "required": ["commitments"],
}


def _llm_extraction_prompt(passages: list[dict], reference_date: date) -> str:
    joined = "\n".join(
        f"[{p['id']}] {p.get('speaker_name', '')}: {p['text']}" for p in passages
    )
    return (
        "You extract measurable, forward-looking executive commitments from an "
        "earnings-call transcript.\n"
        "A measurable commitment states a METRIC, a NUMERIC target, and a "
        "TIMEFRAME/deadline.\n"
        "Rules:\n"
        "- Use ONLY the words stated. Do NOT infer intent, sentiment, tone, "
        "confidence, or body language.\n"
        "- Ignore vague aspirations that have no number.\n"
        "- Copy the target value and the deadline exactly as text; do not do math.\n"
        "- Include ONLY forward-looking commitments: a promise, target, or guidance "
        "about a FUTURE outcome the company intends to achieve.\n"
        "- EXCLUDE statements that report results ALREADY achieved or describe current "
        "status. Examples to EXCLUDE: 'we generated 8% growth', 'net inflows reached "
        "$X', 'closed above its $25B target', 'we have $585 billion in AUM', 'organic "
        "growth was 10% in Q3'. These are results, not commitments.\n\n"
        f"Reference date for relative timeframes: {reference_date.isoformat()}\n\n"
        f"Transcript:\n{joined}\n\n"
        'Return JSON exactly as: {"commitments": [{'
        '"passage_id": string, "executive_name": string, "statement": string, '
        '"metric_name": string, "metric_unit": string, '
        '"direction": one of ["increase","decrease","approximate","complete","range"], '
        '"target_value_text": string, "target_value_number": number, '
        '"deadline_text": string, '
        '"is_forward_looking": boolean, "is_market_signal": boolean}]}\n'
        'Set "is_forward_looking" to true ONLY for a future-oriented promise/target/'
        "guidance, and false for any already-reported result or current-status figure.\n"
        'Set "is_market_signal" to true when the statement reports what a THIRD PARTY '
        "(survey respondents, clients, family offices, investors, the broader market) "
        "intends or expects — NOT a commitment the company itself is making about its "
        'own future. Example (is_market_signal true): "32% of family offices intend to '
        'increase allocations to private credit". Example (is_market_signal false): '
        '"we expect our revenue to grow 20% by 2026". Otherwise set it to false.\n'
        'For target_value_number, write the plainly stated figure as a number '
        '(e.g. "half a billion" -> 500000000, "a fifth"/"20 percent" -> 20). '
        'Do not compute or derive anything; only transcribe the stated figure.\n'
        'If there are none, return {"commitments": []}.'
    )


# Long transcripts are split into character-bounded batches processed in sequence.
# Larger batches mean fewer requests, so the per-request instruction overhead is paid
# fewer times — which lowers total tokens-per-minute against a hosted rate limit — while
# still staying far under the model's context window. Tunable via LLM_BATCH_CHARS.
def _llm_batch_chars() -> int:
    try:
        return max(1000, int(os.getenv("LLM_BATCH_CHARS") or "8000"))
    except ValueError:
        return 8000


_LLM_BATCH_CHARS = _llm_batch_chars()


def _split_text_into_chunks(text: str, max_chars: int) -> list[str]:
    sentences = _SENTENCE_SPLIT.split(text)
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if current and len(current) + len(sentence) + 1 > max_chars:
            chunks.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip() if current else sentence
    if current:
        chunks.append(current)
    return chunks or ([text] if text.strip() else [])


def _llm_batches(passages: list[dict], max_chars: int) -> list[list[dict]]:
    """Group passages into batches under a char budget, splitting oversized passages.

    Each sub-passage keeps its parent passage id so extracted hints reference a
    passage that exists in the assembled case.
    """
    units: list[dict] = []
    for passage in passages:
        text = passage.get("text", "")
        speaker = passage.get("speaker_name")
        pieces = _split_text_into_chunks(text, max_chars) if len(text) > max_chars else [text]
        for piece in pieces:
            if piece.strip():
                units.append({"id": passage["id"], "speaker_name": speaker, "text": piece})

    batches: list[list[dict]] = []
    current: list[dict] = []
    size = 0
    for unit in units:
        unit_len = len(unit["text"])
        if current and size + unit_len > max_chars:
            batches.append(current)
            current = []
            size = 0
        current.append(unit)
        size += unit_len
    if current:
        batches.append(current)
    return batches


def extract_commitment_hints_llm(
    passages: list[dict],
    reference_date: date,
    provider: LLMProvider,
) -> list[dict]:
    """Extract commitment hints using an LLM provider for the natural-language step.

    The LLM only turns prose into structured fields. Every number and date is
    re-parsed here with the same deterministic helpers used by the rule-based
    parser, so no arithmetic or date logic depends on the model. Long transcripts are
    processed in character-bounded batches so a small local model is never asked to
    read more than its context can hold. Raises ``LLMExtractionError`` only if every
    batch fails; the caller can then fall back to the deterministic parser.
    """
    from llm_providers import LLMRequest

    passage_ids = {p["id"] for p in passages}
    fallback_pid = passages[0]["id"] if passages else "passage_1"
    batches = _llm_batches(passages, _LLM_BATCH_CHARS)

    raw_items: list[dict] = []
    errors: list[str] = []
    for batch in batches:
        request = LLMRequest(
            task="commitment_extraction",
            prompt=_llm_extraction_prompt(batch, reference_date),
            json_schema=_LLM_EXTRACTION_SCHEMA,
        )
        response = provider.generate_structured(request)
        if response.error:
            errors.append(response.error)
            continue
        items = response.content.get("commitments")
        if isinstance(items, list):
            raw_items.extend(item for item in items if isinstance(item, dict))
    if not raw_items and errors:
        raise LLMExtractionError(errors[0])

    hints: list[dict] = []
    for index, item in enumerate(raw_items, start=1):
        statement = str(item.get("statement", "")).strip()
        if not statement:
            continue
        # Keep only forward-looking commitments. Trust the model's explicit flag when it
        # says "reported result", and apply a deterministic past-tense backstop for the
        # obvious cases the model may miss.
        if item.get("is_forward_looking") is False or _looks_reported(statement):
            continue
        passage_id = item.get("passage_id")
        if passage_id not in passage_ids:
            passage_id = fallback_pid

        # Deterministic numeric + date parsing. The digit-based parser is primary;
        # the LLM's transcribed number is a fallback only when no digits are present
        # (e.g. "half a billion"). All downstream comparisons/scoring stay deterministic.
        target_value, unit_from_number = _first_number(str(item.get("target_value_text", "")))
        if target_value is None:
            llm_number = item.get("target_value_number")
            if isinstance(llm_number, (int, float)) and not isinstance(llm_number, bool):
                target_value = (
                    str(int(llm_number)) if float(llm_number).is_integer() else str(llm_number)
                )
        # Ground the deadline in the SOURCE statement ONLY. The model's free-text
        # "deadline_text" is not trusted for dates: it can hallucinate a timeframe the
        # source never states — an explicit year ("by 2026") or a relative phrase
        # ("later this year") — and re-parsing that string deterministically would still
        # turn the hallucination into a hard due date. Parsing only the statement mirrors
        # the rule-based parser and keeps every date grounded in stated text; a commitment
        # whose sentence has no timeframe is left with no deadline ("not stated") rather
        # than a fabricated one.
        deadline, deadline_type = _resolve_deadline(statement, reference_date)
        metric = item.get("metric_name") or _detect_metric(statement)
        unit = _sanitize_unit(item.get("metric_unit")) or unit_from_number
        is_percent = unit in ("%", "bps")
        measurable = target_value is not None
        direction = str(item.get("direction", "")).lower()
        operator = _DIRECTION_OPERATOR.get(direction)
        if operator is None:
            operator = _detect_operator(statement, is_percent) if measurable else "unknown"

        confidence = response.confidence if isinstance(response.confidence, (int, float)) else 0.7
        hints.append(
            {
                "id": f"llm_{passage_id}_{index}",
                "passage_id": passage_id,
                "speaker_name": item.get("executive_name"),
                "statement_text": statement,
                "normalized_commitment": statement,
                "metric_name": metric,
                "metric_unit": unit,
                "target_operator": operator,
                "target_value": target_value,
                "baseline_value": None,
                "deadline": deadline,
                "deadline_type": deadline_type,
                "scope": None,
                "measurable": measurable,
                "partial_credit_allowed": is_percent,
                "non_measurable_reason": None
                if measurable
                else "No numeric target detected in the statement.",
                "extraction_confidence": round(float(confidence), 2),
                "is_market_signal": bool(item.get("is_market_signal"))
                or looks_like_market_signal(statement),
            }
        )
    return hints


_ISSUER_SCHEMA = {
    "type": "object",
    "properties": {"company": {"type": "string"}},
    "required": ["company"],
}
# Words that mark an auto-detected "company" as a generic channel/title, not an issuer.
_GENERIC_COMPANY_WORDS = frozenset({
    "business",
    "presentations",
    "presentation",
    "earnings",
    "call",
    "calls",
    "investor",
    "investors",
    "relations",
    "finance",
    "news",
    "media",
    "official",
    "channel",
    "podcast",
    "conference",
    "webcast",
})
# News aggregators / wire services whose site name is the *publisher*, not the issuer
# the article is about (e.g. a Yahoo Finance article about BlackRock). If a detected
# "company" is one of these, override it with the issuer named in the article body.
_PUBLISHER_WORDS = frozenset({
    "yahoo",
    "benzinga",
    "bloomberg",
    "reuters",
    "cnbc",
    "barron",
    "barrons",
    "marketwatch",
    "motley",
    "fool",
    "seekingalpha",
    "insider",
    "forbes",
    "investing",
    "zacks",
    "morningstar",
    "kiplinger",
    "investopedia",
    "thestreet",
    "nasdaq",
    "globenewswire",
    "businesswire",
    "prnewswire",
    "accesswire",
    "cnn",
    "msn",
    "fortune",
    "axios",
})


# Words that mark a name as a document heading rather than an issuer. Over-triggering is
# cheap — it only means the LLM issuer detector runs and, on failure, the original guess
# is kept — while under-triggering leaves a document title standing in for a company.
_DOCUMENT_WORDS = frozenset({
    "powerpoint",
    "transcript",
    "transcripts",
    "remarks",
    "prepared",
    "management",
    "strategy",
    "report",
    "annual",
    "quarterly",
    "commentary",
    "outlook",
    "letter",
    "slides",
    "deck",
    "agenda",
    "minutes",
    "session",
    "meeting",
    "summary",
    "overview",
    "update",
    "results",
    "document",
})
_FILLER_WORDS = frozenset({
    "the", "a", "an", "our", "its", "their", "this", "that",
    "and", "of", "for", "on", "in", "to", "by", "with",
})
# Uppercase letters, digits and separators only, with few letters overall: a ticker or a
# ticker-plus-period code ("BLK", "BLK 4Q24"), not a name. Real names carry lowercase.
_TICKER_SHAPED = re.compile(r"[A-Z0-9][A-Z0-9 \-_/.]*")


def looks_generic_company(name: str) -> bool:
    """True when a company name is missing, only generic channel/title words, or a
    known news publisher/aggregator (which names the outlet, not the issuer).

    Used to decide whether to override a mis-detected issuer (e.g. the YouTube channel
    "Business Presentations" or a "Yahoo Finance" article byline) with the real issuer
    detected from the article/transcript body itself.
    """
    raw = (name or "").strip()
    tokens = [token.lower() for token in re.findall(r"[A-Za-z]+", raw)]
    if not tokens:
        return True
    if any(token in _PUBLISHER_WORDS for token in tokens):
        return True
    if all(token in _GENERIC_COMPANY_WORDS for token in tokens):
        return True
    # A bare ticker ("BLK", "ICM", "BLK 4Q24") reads as a company but names no issuer.
    if _TICKER_SHAPED.fullmatch(raw) and sum(len(token) for token in tokens) <= 6:
        return True
    # A document heading rather than a name ("Our Growing Together strategy",
    # "PowerPoint Presentation", "management prepared remarks").
    if any(token in _DOCUMENT_WORDS for token in tokens):
        return True
    # A single filler word ("the", "our", "management") left over from a truncated title.
    if len(tokens) == 1 and tokens[0] in _FILLER_WORDS:
        return True
    # Real issuer names are short. Anything this long is a title or a sentence.
    return len(tokens) > 6


def detect_issuer(passages: list[dict], provider: LLMProvider) -> str:
    """Identify the company the text is about, via the LLM (robust to caption typos
    like "Black Rockck" and to news bylines like "Yahoo Finance"). Works for earnings
    transcripts, press releases, and news articles. Returns "" on failure/uncertainty.
    """
    from llm_providers import LLMRequest

    sample = " ".join(passage.get("text", "") for passage in passages)[:3000]
    if not sample.strip():
        return ""
    prompt = (
        "The following is an earnings-call transcript, press release, or news article. "
        "Identify the company whose own executives, results, or commitments it is about "
        "(the subject company — NOT the news outlet, wire service, or website that "
        "published it). Reply with JSON {\"company\": \"<name>\"} using the commonly used "
        'company name (e.g. "BlackRock", not "Yahoo Finance"). If you cannot tell, use '
        "an empty string.\n\n"
        f"Text excerpt:\n{sample}"
    )
    response = provider.generate_structured(
        LLMRequest(task="issuer_detect", prompt=prompt, json_schema=_ISSUER_SCHEMA)
    )
    if response.error:
        return ""
    return str(response.content.get("company", "")).strip()


_EXECUTIVE_SCHEMA = {
    "type": "object",
    "properties": {"executive": {"type": "string"}},
    "required": ["executive"],
}


def detect_executive(passages: list[dict], provider: LLMProvider, company: str = "") -> str:
    """Identify the person (an executive) whose statements/commitments the text
    attributes, via the LLM. Handles "CEO Larry Fink" (role-before-name), avoids
    company names ("BlackRock Inc."), and returns "" on failure/uncertainty.
    """
    from llm_providers import LLMRequest

    sample = " ".join(passage.get("text", "") for passage in passages)[:3000]
    if not sample.strip():
        return ""
    about = f" about {company}" if company else ""
    prompt = (
        f"In this text{about}, identify the single company executive (a real person's "
        "name) whose statements, guidance, or commitments it reports — for example "
        "a CEO or CFO who is quoted or paraphrased. Reply with JSON "
        '{"executive": "<Full Name>"}. Use the person\'s name only, never a company '
        "name or job title. If no specific person is named, use an empty string.\n\n"
        f"Text excerpt:\n{sample}"
    )
    response = provider.generate_structured(
        LLMRequest(task="executive_detect", prompt=prompt, json_schema=_EXECUTIVE_SCHEMA)
    )
    if response.error:
        return ""
    return str(response.content.get("executive", "")).strip()


_SPEAKER_LINE = re.compile(
    r"^(?P<name>[A-Z][A-Za-z.'\-]+(?:\s+[A-Z][A-Za-z.'\-]+){0,3})\s*:\s*(?P<text>.+)$"
)


def _finalize_passage(passages: list[dict], speaker: str, buffer: list[str]) -> None:
    text = " ".join(part.strip() for part in buffer if part.strip()).strip()
    if not text:
        return
    passages.append(
        {
            "id": f"passage_{len(passages) + 1}",
            "sequence": len(passages) + 1,
            "speaker_name": speaker,
            "text": text,
        }
    )


def extract_commitments_hybrid(
    passages: list[dict],
    reference_date: date,
    provider: LLMProvider,
) -> list[dict]:
    """Fast candidate-finding + LLM refinement.

    The deterministic parser scans the full transcript (cheap, any length) to find
    sentences that look like commitments. Only those candidate sentences are sent to
    the LLM, which cleans up the metric/operator/value/deadline and — importantly for
    earnings calls — filters out reported results ("we generated 8%") from forward
    commitments ("we expect 8%"). This keeps the LLM input small (a few KB) so it is
    fast, while still covering the whole transcript.

    Raises ``LLMExtractionError`` if the LLM fails on every batch, so the caller can
    fall back to the raw parser output.
    """
    candidates = extract_commitment_hints(passages, reference_date)
    if not candidates:
        return []
    candidate_passages = [
        {
            "id": candidate["passage_id"],
            "speaker_name": candidate.get("speaker_name"),
            "text": candidate["statement_text"],
        }
        for candidate in candidates
    ]
    return extract_commitment_hints_llm(candidate_passages, reference_date, provider)


def split_transcript_into_passages(
    transcript: str,
    default_speaker: str,
) -> list[dict]:
    """Split raw transcript text into passages by speaker turn or paragraph.

    A line like ``Name: text`` starts a new speaker turn; following non-labeled
    lines are treated as continuations of that turn. Transcripts with no speaker
    labels fall back to blank-line paragraph splitting. Returns dicts with ``id``,
    ``sequence``, ``speaker_name``, and ``text``.
    """
    lines = transcript.splitlines()
    has_speaker_labels = any(_SPEAKER_LINE.match(line.strip()) for line in lines)

    passages: list[dict] = []
    if has_speaker_labels:
        speaker = default_speaker
        buffer: list[str] = []
        for line in lines:
            stripped = line.strip()
            match = _SPEAKER_LINE.match(stripped)
            if match:
                _finalize_passage(passages, speaker, buffer)
                speaker = match.group("name").strip()
                buffer = [match.group("text").strip()]
            elif stripped:
                buffer.append(stripped)
        _finalize_passage(passages, speaker, buffer)
        return passages

    # No speaker labels: split on blank lines into paragraph passages.
    blocks = [block.strip() for block in re.split(r"\n\s*\n", transcript) if block.strip()]
    if not blocks:
        blocks = [line.strip() for line in lines if line.strip()]
    for block in blocks:
        _finalize_passage(passages, default_speaker, [block])
    return passages


def _slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    return slug or "issuer"


def build_transcript_case(
    *,
    transcript: str,
    company: str,
    executive: str,
    publication_date: str,
    title: str | None = None,
    ticker: str | None = None,
    issuer_id: str | None = None,
    as_of_date: str | None = None,
    source_quality_tier: str = "issuer_primary",
    evidence_repository: list[dict] | None = None,
    commitment_hints: list[dict] | None = None,
) -> dict:
    """Assemble a workflow ``case`` dict from a raw transcript.

    ``publication_date`` must be an ISO date (YYYY-MM-DD); it anchors relative
    deadline phrases like "next year". ``as_of_date`` is the date commitments are
    evaluated against (defaults to ``publication_date``); deadlines after it are
    treated as not-yet-due. Evidence is optional: with none supplied, commitments
    resolve to pending/unverifiable rather than being penalized.

    ``commitment_hints`` may be supplied by a caller that already ran extraction
    (e.g. the LLM path); otherwise the deterministic parser is used.
    """
    reference = date.fromisoformat(publication_date)
    issuer = issuer_id or _slug(company)
    doc_id = f"src_{issuer}"

    passages = split_transcript_into_passages(transcript, default_speaker=executive)
    for passage in passages:
        passage["source_document_id"] = doc_id
    hints = (
        commitment_hints
        if commitment_hints is not None
        else extract_commitment_hints(passages, reference_date=reference)
    )

    source_document = {
        "id": doc_id,
        "issuer_id": issuer,
        "company": company,
        "ticker": ticker,
        "executive": executive,
        "source_type": "transcript",
        "title": title or f"{company} transcript ({publication_date})",
        "publication_date": publication_date,
        "publisher": company,
        "source_quality_tier": source_quality_tier,
        "is_demo_data": False,
    }
    return {
        "as_of_date": as_of_date or publication_date,
        "source_document": source_document,
        "passages": passages,
        "source_documents": [{"id": doc_id}],
        "commitment_hints": hints,
        "evidence_repository": evidence_repository or [],
    }
