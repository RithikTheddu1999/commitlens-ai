"""Opt-in web evidence search + LLM judgment for extracted commitments.

For each commitment this: builds a search query, runs a free DuckDuckGo search
(``ddgs``, no API key), asks the LLM to judge whether the returned snippets support
or contradict the commitment (using ONLY the snippets), and then does the
numeric comparison in deterministic Python. Every finding carries its source URL and
the exact quote so a human can verify it.

This is opt-in and network-dependent; it is gated by ENABLE_EVIDENCE_SEARCH. It is a
research aid: a 3B local model's judgments are rough, so treat results as cited leads,
not trusted verdicts.
"""

from __future__ import annotations

import re
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from llm_providers import LLMProvider


class EvidenceSearchError(RuntimeError):
    pass


# Magnitude words are multipliers, never units of measure — the numeric value is
# already fully expanded, so they must not be shown in the unit slot.
_SCALE_WORDS = frozenset({"billion", "bn", "million", "mn", "thousand", "k", "trillion", "tn"})


# Domains we trust more for financial facts. Findings from these are marked higher
# quality; others are still shown but flagged lower.
_AUTHORITATIVE = (
    "sec.gov",
    "reuters.com",
    "bloomberg.com",
    "wsj.com",
    "ft.com",
    "cnbc.com",
    "businesswire.com",
    "prnewswire.com",
    "seekingalpha.com",
    "fool.com",
    "finance.yahoo.com",
    "marketwatch.com",
    "nasdaq.com",
    "marketbeat.com",
    "investors.com",
    "barrons.com",
)

# Social/forum/video domains plus low-quality scraper/aggregator sites are excluded —
# not usable as financial evidence.
_EXCLUDED = (
    "facebook.com",
    "twitter.com",
    "x.com",
    "reddit.com",
    "youtube.com",
    "instagram.com",
    "tiktok.com",
    "linkedin.com",
    "quora.com",
    # Auto-generated stat scrapers and low-signal aggregators that produced spurious
    # number matches (e.g. EPS reported as buybacks, a Russian-language AUM page).
    "stocknear.com",
    "businesstats.com",
    "tikr.com",
    "mail.ru",
    "wallmine.com",
    "simplywall.st",
)

# Only ``found`` is validated. The verdict is driven by the deterministic numeric
# compare, and every other field is read defensively with ``.get()`` and coerced, so
# a hosted model returning ``reported_value`` as a string/null or omitting ``supports``
# must not error out the whole commitment — it should degrade to no/insufficient
# evidence instead. Keeping the strict types here would reject usable responses.
_JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "found": {"type": "boolean"},
    },
    "required": ["found"],
}


# Generic words that are not distinctive of a specific issuer, so they must not be used
# to "confirm" that a snippet is about the target company.
_GENERIC_COMPANY_WORDS = frozenset({
    "business", "presentations", "presentation", "earnings", "call", "calls",
    "investor", "investors", "relations", "finance", "news", "media", "official",
    "channel", "podcast", "conference", "webcast", "the", "and", "inc", "corp",
    "corporation", "company", "group", "holdings", "ltd", "llc", "plc", "co",
    "capital", "markets", "partners",
})


def _company_tokens(company: str) -> list[str]:
    """Distinctive alphabetic tokens (>=4 chars) of a company name, longest first."""
    tokens = [
        token
        for token in re.findall(r"[A-Za-z]{4,}", company or "")
        if token.lower() not in _GENERIC_COMPANY_WORDS
    ]
    return sorted(tokens, key=len, reverse=True)


def _names_company(text: str, company: str) -> bool:
    """True if the text references the target company by a distinctive token.

    When the company name has no distinctive token (e.g. a generic channel name like
    "Business Presentations"), returns False so unrelated evidence is not trusted.
    """
    tokens = _company_tokens(company)
    if not tokens:
        return False
    low = text.lower()
    return any(token.lower() in low for token in tokens)


def _mostly_latin(text: str) -> bool:
    """True if the text is predominantly Latin script (i.e. English-ish).

    Snippets in other scripts (e.g. Cyrillic) are dropped: the judge cannot be
    trusted to read them and they produced spurious matches.
    """
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return True
    latin = sum(1 for ch in letters if ord(ch) < 0x250)
    return latin / len(letters) >= 0.8


def _domain(url: str) -> str:
    match = re.search(r"https?://([^/]+)/?", url or "")
    host = (match.group(1) if match else "").lower()
    return host[4:] if host.startswith("www.") else host


def _source_tier(url: str) -> str:
    domain = _domain(url)
    return "authoritative" if any(domain.endswith(a) for a in _AUTHORITATIVE) else "other"


_QUARTER_WORDS = {
    "fourth quarter": 4,
    "third quarter": 3,
    "second quarter": 2,
    "first quarter": 1,
    "q4": 4,
    "q3": 3,
    "q2": 2,
    "q1": 1,
}


def _extract_year(text: str | None) -> str | None:
    match = re.search(r"\b(20\d{2})\b", text or "")
    return match.group(1) if match else None


_MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8,
    "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
}


def _parse_full_date(text: str | None) -> date | None:
    """Parse a full calendar date from text: ISO, "October 1, 2024", or "1 October 2024"."""
    if not text:
        return None
    iso = re.search(r"\b(20\d{2})-(\d{2})-(\d{2})\b", text)
    if iso:
        try:
            return date(int(iso.group(1)), int(iso.group(2)), int(iso.group(3)))
        except ValueError:
            return None
    low = text.lower()
    mdy = re.search(r"\b([a-z]{3,9})\.?\s+(\d{1,2}),?\s+(20\d{2})\b", low)
    dmy = re.search(r"\b(\d{1,2})\s+([a-z]{3,9})\.?\s+(20\d{2})\b", low)
    for match, order in ((mdy, "mdy"), (dmy, "dmy")):
        if not match:
            continue
        month_name = match.group(1) if order == "mdy" else match.group(2)
        day_str = match.group(2) if order == "mdy" else match.group(1)
        month = _MONTHS.get(month_name)
        if not month:
            continue
        try:
            return date(int(match.group(3)), month, int(day_str))
        except ValueError:
            return None
    return None


def _extract_quarter(text: str | None) -> int | None:
    low = (text or "").lower()
    for phrase, quarter in _QUARTER_WORDS.items():
        if phrase in low:
            return quarter
    return None


def _expected_period(statement: str, deadline: str | None) -> tuple[str | None, int | None, str]:
    """Return (year, quarter, human label) the commitment's outcome belongs to.

    The year comes from the deadline (falling back to a year named in the statement);
    the quarter, if any, from the statement wording. The label is what the judge is
    told to match evidence against.
    """
    year = (deadline[:4] if deadline else None) or _extract_year(statement)
    quarter = _extract_quarter(statement)
    if year and quarter:
        label = f"Q{quarter} {year} (or full-year {year}) results"
    elif year:
        label = f"fiscal year {year} results"
    else:
        label = "the exact period stated in the commitment"
    return year, quarter, label


def build_query(company: str, metric_name: str, deadline: str | None) -> str:
    year = deadline[:4] if deadline else ""
    metric = metric_name.replace("_", " ")
    return " ".join(
        part for part in (company, metric, year, "actual reported results") if part
    ).strip()


def web_search(query: str, max_results: int = 6) -> list[dict]:
    try:
        from ddgs import DDGS
    except ImportError as exc:
        raise EvidenceSearchError(
            "ddgs is not installed. Install it with: "
            "backend/api/.venv/bin/pip install -r backend/api/requirements-optional.txt"
        ) from exc
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
    except Exception as exc:
        raise EvidenceSearchError(f"Web search failed: {type(exc).__name__}: {exc}") from exc
    hits = []
    for item in results:
        url = item.get("href", "") or item.get("url", "")
        domain = _domain(url)
        if any(domain.endswith(bad) for bad in _EXCLUDED):
            continue
        # Never use an earnings-call transcript as evidence: it is often the very call
        # the commitment was made in, so it would "verify" a statement against itself.
        # Outcomes belong in later filings / press releases / news, not the transcript.
        if "transcript" in url.lower():
            continue
        title = item.get("title", "")
        snippet = item.get("body", "") or ""
        # Drop non-English results; the judge can't read them reliably.
        if not _mostly_latin(f"{title} {snippet}"):
            continue
        hits.append(
            {
                "title": title,
                "url": url,
                "snippet": snippet,
            }
        )
    # Prefer authoritative sources first while keeping the rest.
    hits.sort(key=lambda h: _source_tier(h["url"]) != "authoritative")
    return hits


def _judge_prompt(
    company: str, statement: str, target_text: str, period_label: str, hits: list[dict]
) -> str:
    numbered = "\n".join(
        f"[{i}] ({_domain(h['url'])}) {h['title']}: {h['snippet']}"
        for i, h in enumerate(hits)
    )
    return (
        "You verify a company commitment against web search snippets. Use ONLY the "
        "snippets below; do not use outside knowledge.\n\n"
        f"Company: {company}\n"
        f"Commitment: {statement}\n"
        f"Target: {target_text}\n"
        f"Reporting period the outcome must come from: {period_label}\n\n"
        f"Snippets:\n{numbered}\n\n"
        "Find the snippet that reports the ACTUAL result for THIS metric AND THIS "
        "reporting period. Rules:\n"
        f"- The result MUST be about {company}. If a snippet is about a DIFFERENT "
        'company, it does NOT count — set "found" to false.\n'
        "- The result MUST be for the reporting period above. If a snippet reports a "
        "different quarter or year (e.g. a later quarter), it does NOT count — set "
        '"found" to false.\n'
        "- Always fill \"period\" with the exact period the number you report is for "
        "(e.g. 'Q4 2025', 'fiscal year 2025').\n"
        '- If no snippet reports this metric for this period, set "found" to false.\n\n'
        'Return JSON: {"found": bool, "supports": "supports|contradicts|unclear", '
        '"reported_value": number, "unit": string, "period": string, '
        '"quote": string (exact sentence from a snippet), "source_index": number}'
    )


def _to_decimal(value: Any) -> Decimal | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None


def _deterministic_outcome(
    operator: str,
    target: Decimal | None,
    reported: Decimal | None,
    deadline: str | None,
    as_of: date,
) -> str:
    """Compare reported evidence to the target in pure Python.

    Returns: met, missed, on_track, behind, contradicted-adjacent 'unclear', or
    'no_comparison' when values are missing.
    """
    if target is None or reported is None:
        return "no_comparison"
    if operator in (">=", ">"):
        meets = reported >= target if operator == ">=" else reported > target
    elif operator in ("<=", "<"):
        meets = reported <= target if operator == "<=" else reported < target
    elif operator == "=":
        meets = reported == target
    else:
        return "no_comparison"

    deadline_passed = deadline is not None and deadline <= as_of.isoformat()
    if deadline_passed:
        return "met" if meets else "missed"
    return "on_track" if meets else "behind"


def verify_commitment(
    *,
    company: str,
    statement: str,
    metric_name: str,
    target_operator: str,
    target_value: Any,
    metric_unit: str | None,
    deadline: str | None,
    as_of_date: str,
    provider: LLMProvider,
) -> dict:
    """Search the web and judge a single commitment. Returns a finding dict.

    Numeric comparison is deterministic; the LLM only reads snippets. Raises
    ``EvidenceSearchError`` only on search/provider failure.
    """
    from llm_providers import LLMRequest

    query = build_query(company, metric_name, deadline)
    hits = web_search(query)
    if not hits:
        return {"status": "no_evidence", "query": query, "sources": [], "reasoning": "No search results."}

    expected_year, _expected_quarter, period_label = _expected_period(statement, deadline)
    target_text = f"{target_operator} {target_value} {metric_unit or ''}".strip()
    response = provider.generate_structured(
        LLMRequest(
            task="evidence_judge",
            prompt=_judge_prompt(company, statement, target_text, period_label, hits),
            json_schema=_JUDGE_SCHEMA,
        )
    )
    if response.error:
        raise EvidenceSearchError(response.error)
    content = response.content
    if not content.get("found"):
        return {
            "status": "no_evidence",
            "query": query,
            "sources": [{"url": h["url"], "title": h["title"], "tier": _source_tier(h["url"])} for h in hits[:3]],
            "reasoning": "No snippet reported an actual result for this metric in the target period.",
        }

    # Reject evidence from the wrong reporting period: a number for a different year is
    # not proof this commitment was met (e.g. Q1-2026 buybacks vs a Q4-2025 target).
    reported_year = _extract_year(content.get("period")) or _extract_year(content.get("quote"))
    if expected_year and reported_year and reported_year != expected_year:
        return {
            "status": "wrong_period",
            "query": query,
            "reported_value": None,
            "period": content.get("period"),
            "quote": content.get("quote"),
            "sources": [{"url": h["url"], "title": h["title"], "tier": _source_tier(h["url"])} for h in hits[:3]],
            "reasoning": (
                f"Closest evidence was for {reported_year}, but this commitment's "
                f"outcome belongs to {expected_year}. No same-period result was found."
            ),
        }

    idx = content.get("source_index")
    source = hits[int(idx)] if isinstance(idx, (int, float)) and 0 <= int(idx) < len(hits) else hits[0]

    # Reject evidence that is not about the target company. Without this, a query built
    # from a mis-detected company name matches an unrelated issuer (e.g. Carlyle's GNA
    # figure for a BlackRock commitment).
    evidence_text = f"{source['title']} {source['snippet']} {content.get('quote') or ''}"
    if not _names_company(evidence_text, company):
        return {
            "status": "no_evidence",
            "query": query,
            "sources": [{"url": h["url"], "title": h["title"], "tier": _source_tier(h["url"])} for h in hits[:3]],
            "reasoning": (
                f"Evidence found did not reference {company}. If the company name is "
                "wrong (e.g. a channel name), correct it and re-run."
            ),
        }

    reported = _to_decimal(content.get("reported_value"))

    # Completion commitments ("close the GIP transaction in Q3 2024") are verified by
    # evidence the event happened by the deadline, not by a numeric compare. The judge
    # already found a same-period result (found=true, not wrong-period), so treat it as
    # completed — met if by the deadline year, else missed.
    if target_operator == "complete_by":
        deadline_year = deadline[:4] if deadline else None
        # A quarter/month deadline (not year-end) needs a real date to confirm timing.
        annual_deadline = deadline is not None and deadline.endswith("-12-31")
        completed_on = _parse_full_date(content.get("period")) or _parse_full_date(content.get("quote"))
        if completed_on and deadline:
            # Full completion date vs the exact deadline — catches closing just after.
            deadline_date = date.fromisoformat(deadline)
            status = "met" if completed_on <= deadline_date else "missed"
            reasoning = (
                f"Completed {completed_on.isoformat()} vs target by {deadline}"
                + (" (on time)." if status == "met" else " — after the deadline.")
            )
        elif reported_year and deadline_year and reported_year != deadline_year:
            status = "met" if reported_year < deadline_year else "missed"
            reasoning = f"Completed in {reported_year} vs target by {deadline_year}."
        elif reported_year and annual_deadline:
            status = "met"
            reasoning = f"Completed in {reported_year} vs a year-end {deadline_year} target."
        else:
            # Same-year (or unknown) evidence with a quarter/month deadline: cannot prove
            # it happened BY the deadline, so do not optimistically claim it was met.
            status = "insufficient_evidence"
            reasoning = (
                "Evidence mentions completion but not a date that confirms it happened "
                f"by {deadline or 'the deadline'}."
            )
        return {
            "status": status,
            "query": query,
            "reported_value": None,
            "reported_unit": None,
            "period": content.get("period"),
            "quote": content.get("quote"),
            "source": {"url": source["url"], "title": source["title"], "tier": _source_tier(source["url"])},
            "sources": [{"url": h["url"], "title": h["title"], "tier": _source_tier(h["url"])} for h in hits[:5]],
            "reasoning": reasoning,
        }

    # Require a real extracted number for a verdict; the model's bare
    # supports/contradicts (without a value) is too unreliable to trust.
    if reported is None:
        status = "insufficient_evidence"
    else:
        status = _deterministic_outcome(
            target_operator,
            _to_decimal(target_value),
            reported,
            deadline,
            date.fromisoformat(as_of_date),
        )
        if status == "no_comparison":
            status = "insufficient_evidence"

    reported_unit = content.get("unit")
    if isinstance(reported_unit, str) and reported_unit.strip().lower() in _SCALE_WORDS:
        # A scale word ("million"/"billion") is a multiplier, not a unit; the value is
        # already fully expanded, so dropping it avoids "71600000 million".
        reported_unit = None
    return {
        "status": status,
        "query": query,
        "reported_value": str(reported) if reported is not None else None,
        "reported_unit": reported_unit,
        "period": content.get("period"),
        "quote": content.get("quote"),
        "source": {"url": source["url"], "title": source["title"], "tier": _source_tier(source["url"])},
        "sources": [{"url": h["url"], "title": h["title"], "tier": _source_tier(h["url"])} for h in hits[:5]],
        "reasoning": f"Reported {content.get('reported_value')} vs target {target_text}.",
    }
