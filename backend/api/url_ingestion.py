"""Opt-in ingestion of a transcript from a public URL.

This is a convenience layer over the paste-a-transcript feature: it fetches text
from a URL and returns it so the user can review/edit before analysis. Supported:

- YouTube: the public oEmbed endpoint plus ``youtube-transcript-api`` (existing
  caption track only, never a video/audio download).
- Press releases / articles / any web page: extracted with a robust, layered
  pipeline — Jina Reader (``r.jina.ai``, the same free keyless engine agent-reach
  uses for web pages; renders JavaScript) → ``trafilatura`` (offline heuristic
  fallback) → a stdlib paragraph parser (last resort).

It is:

- Free: no paid APIs or keys (an optional ``JINA_API_KEY`` only raises rate limits).
- Opt-in: it performs live network requests, so the API gates it behind an explicit
  flag rather than running it in the default offline demo.
- Best-effort: caption tracks and article HTML vary; when every extractor comes up
  short it raises ``IngestionError`` so the caller can fall back to pasting text.

It never downloads video/audio and never persists fetched content to disk.
"""

from __future__ import annotations

import json
import os
import re
import urllib.parse
import urllib.request
from datetime import date
from html.parser import HTMLParser

_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) CommitLens/1.0 Safari/537.36"
)
_YOUTUBE_HOSTS = {"youtube.com", "m.youtube.com", "music.youtube.com", "youtu.be"}
# Markers after which a video/article title is usually no longer the company name.
_TITLE_CUT = re.compile(
    r"\s*(?:[|\-–—:]|\bQ[1-4]\b|\bFY\b|\b20\d{2}\b|earnings|investor|quarter|"
    r"results|call|conference|webcast|full[-\s]?year|half[-\s]?year|announces)",
    re.IGNORECASE,
)


class IngestionError(RuntimeError):
    """Raised when a URL cannot be turned into usable transcript text."""


def _http_get(
    url: str, *, timeout: float = 15.0, headers: dict[str, str] | None = None
) -> bytes:
    merged = {"User-Agent": _USER_AGENT, **(headers or {})}
    request = urllib.request.Request(url, headers=merged)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            return response.read()
    except Exception as exc:  # network, HTTP, timeout, TLS
        raise IngestionError(f"Could not fetch URL: {type(exc).__name__}: {exc}") from exc


def detect_source_type(url: str) -> str:
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    host = host[4:] if host.startswith("www.") else host
    return "youtube" if host in _YOUTUBE_HOSTS else "article"


def youtube_video_id(url: str) -> str | None:
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").lower()
    if host.endswith("youtu.be"):
        candidate = parsed.path.lstrip("/").split("/")[0]
        return candidate or None
    if "youtube.com" in host:
        query = urllib.parse.parse_qs(parsed.query)
        if "v" in query and query["v"]:
            return query["v"][0]
        match = re.match(r"/(?:shorts|live|embed)/([^/?#]+)", parsed.path)
        if match:
            return match.group(1)
    return None


def company_from_title(title: str) -> str:
    """Take the company prefix of a title ("Acme Corp Q2 2026 Earnings Call" -> "Acme
    Corp"). Returns "" when the title starts with a cut marker and so has no company
    prefix — e.g. "Q2 2025 Lowe's Companies Inc Earnings Call on August 20, 2025".
    Returning the whole title there would hand a document heading to the caller as if it
    were an issuer; "" instead lets the LLM issuer detector run on the body.
    """
    if not title:
        return ""
    return _TITLE_CUT.split(title, maxsplit=1)[0].strip()


# Titles of documents (PDF/Office files) are filenames or headings, never issuer names:
# "BLK-Investor-Day-2025-WEB", "PowerPoint Presentation", "icm-2025-prepared-remarks".
_DOCUMENT_URL = re.compile(r"\.(?:pdf|docx?|pptx?|xlsx?)(?:$|[?#])", re.IGNORECASE)
_DOCUMENT_TITLE = re.compile(r"\.(?:pdf|docx?|pptx?|xlsx?)\s*$", re.IGNORECASE)


def is_document_source(url: str, title: str = "") -> bool:
    """True when the source is a document rather than a web page, so its title must not
    be used to infer the issuer.
    """
    path = urllib.parse.urlparse(url).path
    return bool(_DOCUMENT_URL.search(path) or _DOCUMENT_TITLE.search(title or ""))


# Best-effort executive-name detection from title/description/article text. These are
# heuristics over stated text (a name near a role or a speaking verb); they never infer
# identity from anything visual or behavioral.
_NAME = r"[A-Z][a-z]+(?:\s+[A-Z][a-z'.\-]+){1,2}"
_ROLE = (
    r"(?:Chief\s+[A-Z][a-z]+(?:\s+Officer)?|CEO|CFO|COO|CTO|President|"
    r"Chair(?:man|woman|person)?|Managing Director|Director of\s+[A-Z][a-z]+|"
    r"Vice President|EVP|SVP|Head of\s+[A-Z][a-z]+|Global Head)"
)
# A trailing corporate suffix marks a match as a company, not a person ("Rock Inc.").
_COMPANY_SUFFIX = re.compile(
    r"\b(?:Inc|Incorporated|Corp|Corporation|Co|Company|LLC|LLP|Ltd|Limited|PLC|"
    r"Group|Holdings|Partners|Capital|AG|SA|NV)\.?$",
    re.IGNORECASE,
)
# The lookbehind ``(?<![A-Za-z])`` stops a name from starting mid-word — e.g. matching
# "Rock Inc." inside "BlackRock Inc.". Patterns handle role-before-name ("CEO Larry
# Fink") and name-before-role ("Jane Doe, CFO"), plus attribution verbs.
_EXEC_PATTERNS = (
    rf"\b{_ROLE}\s+({_NAME})",
    rf"(?<![A-Za-z])({_NAME})\s*,?\s+{_ROLE}\b",
    rf"(?<![A-Za-z])({_NAME})\s+(?:breaks down|break down|discusses|explains|shares|"
    rf"walks|talks about|joins|sits down|on how|on why|says|said|tells|reflects|"
    rf"warned|added|noted|reiterated)",
    rf"(?:with|by|featuring|hosted by|guest:?)\s+({_NAME})",
)


def guess_executive(*texts: str) -> str:
    # Search each text separately so a name at the start of one piece is not glued to
    # the trailing Title-Case word of another (e.g. "...Bottom Line" + "Jaime Magyera").
    # finditer (not search) lets us skip a company-looking match and keep scanning.
    for text in texts:
        if not text:
            continue
        for pattern in _EXEC_PATTERNS:
            for match in re.finditer(pattern, text):
                candidate = match.group(1).strip()
                if candidate and not _COMPANY_SUFFIX.search(candidate):
                    return candidate
    return ""


def resolve_executive(guess: str, transcript: str, company: str = "") -> str:
    """Return the real executive, overriding a weak/blank regex guess by having the LLM
    read the article body. Mirrors :func:`resolve_company`: runs only when a real
    provider (ollama/groq) is set, and falls back to ``guess`` on any failure so
    ingestion never breaks. Fixes news-article cases like "CEO Larry Fink" (role before
    name) that the regex mis-reads (e.g. "Rock Inc." from "BlackRock Inc. CEO ...").
    """
    from commitment_extraction import detect_executive, split_transcript_into_passages

    provider_name = (os.getenv("LLM_PROVIDER") or "mock").lower()
    if provider_name not in ("ollama", "groq"):
        return guess
    try:
        from llm_providers import build_provider

        passages = split_transcript_into_passages(transcript, default_speaker="Speaker")
        detected = detect_executive(passages, build_provider(provider_name), company)
    except Exception:
        return guess
    # Accept only a plausible person: 2+ Title-case tokens and not a company name.
    if (
        detected
        and len(detected.split()) >= 2
        and not _COMPANY_SUFFIX.search(detected)
    ):
        return detected
    return guess


def resolve_company(guess: str, transcript: str) -> str:
    """Return the real issuer, overriding a generic guess (e.g. the YouTube channel
    name "Business Presentations") by having the LLM read the transcript.

    Runs only when the guess looks generic and a real provider (ollama/groq) is set; on
    any failure it returns the original guess so ingestion never breaks. This is why the
    company field is correct in the modal before analysis, which the web verifier needs.
    """
    from commitment_extraction import (
        detect_issuer,
        looks_generic_company,
        split_transcript_into_passages,
    )

    if not looks_generic_company(guess):
        return guess
    provider_name = (os.getenv("LLM_PROVIDER") or "mock").lower()
    if provider_name not in ("ollama", "groq"):
        return guess
    try:
        from llm_providers import build_provider

        passages = split_transcript_into_passages(transcript, default_speaker="Speaker")
        detected = detect_issuer(passages, build_provider(provider_name))
    except Exception:
        return guess
    if detected and not looks_generic_company(detected):
        return detected
    return guess


def _youtube_company(title: str, author: str) -> str:
    """Pick the issuer name. Prefer a company named in an earnings-style title (which
    handles third-party re-upload channels); otherwise fall back to the channel name.
    """
    # "<Company> Q1 2026 ... Earnings ..." or "$TICKER <Company> ... Earnings ..."
    match = re.search(
        r"([A-Z][A-Za-z.&'\-]+(?:\s+[A-Z][A-Za-z.&'\-]+)*)\s+"
        r"(?:Q[1-4]|first|second|third|fourth|full[-\s]?year|half[-\s]?year|FY)\b"
        r"[^.]*?earnings",
        title,
        re.IGNORECASE,
    )
    if match:
        # Strip a leading ticker token ("$BLK" or "BLK") when a real name follows.
        candidate = re.sub(r"^\$?[A-Z]{1,6}\s+(?=[A-Z][a-z])", "", match.group(1)).strip()
        if candidate:
            return candidate
    return author or company_from_title(title)


def _youtube_oembed(url: str) -> tuple[str, str]:
    try:
        oembed_url = (
            "https://www.youtube.com/oembed?url="
            + urllib.parse.quote(url, safe="")
            + "&format=json"
        )
        data = json.loads(_http_get(oembed_url))
        return str(data.get("title", "")).strip(), str(data.get("author_name", "")).strip()
    except (IngestionError, json.JSONDecodeError, ValueError):
        return "", ""


def _youtube_watch_meta(url: str) -> tuple[str, str | None]:
    """Best-effort (description, publish_date) from the watch page HTML."""
    try:
        html = _http_get(url).decode("utf-8", errors="replace")
    except IngestionError:
        return "", None

    description = ""
    match = re.search(r'"shortDescription":"((?:\\.|[^"\\])*)"', html)
    if match:
        try:
            description = json.loads('"' + match.group(1) + '"')
        except json.JSONDecodeError:
            description = ""

    publish_date = None
    date_match = re.search(r'"publishDate":"(\d{4}-\d{2}-\d{2})', html) or re.search(
        r'itemprop="datePublished"[^>]*content="(\d{4}-\d{2}-\d{2})', html
    )
    if date_match:
        publish_date = date_match.group(1)

    return description, publish_date


def fetch_youtube(url: str) -> dict:
    video_id = youtube_video_id(url)
    if not video_id:
        raise IngestionError("Could not parse a YouTube video ID from the URL.")

    title, author = _youtube_oembed(url)
    description, publish_date = _youtube_watch_meta(url)

    try:
        from youtube_transcript_api import YouTubeTranscriptApi
    except ImportError as exc:
        raise IngestionError(
            "youtube-transcript-api is not installed. Install it with: "
            "backend/api/.venv/bin/pip install -r backend/api/requirements-optional.txt"
        ) from exc

    try:
        fetched = YouTubeTranscriptApi().fetch(video_id)
    except Exception as exc:
        raise IngestionError(
            f"Could not fetch captions ({type(exc).__name__}). The video may have "
            "captions disabled, be age-restricted, or be region-blocked. Paste the "
            "transcript manually instead."
        ) from exc

    text = " ".join(
        snippet.text.strip() for snippet in fetched if getattr(snippet, "text", "").strip()
    )
    if not text.strip():
        raise IngestionError("The caption track was empty.")

    company = resolve_company(_youtube_company(title, author), text)
    executive = resolve_executive(
        guess_executive(title, description, text[:3000]), text, company
    )
    return {
        "transcript": text,
        "company": company,
        "executive": executive,
        "title": title,
        "description": description,
        "source_type": "youtube",
        "source_url": url,
        "publication_date": publish_date,
        "note": (
            "Fetched the existing caption track (no video download). Review the "
            "company and executive; the executive is a best-effort guess from the "
            "video description."
        ),
    }


class _ArticleParser(HTMLParser):
    """Collect readable paragraph text, skipping scripts, styles, and chrome."""

    _SKIP = {"script", "style", "nav", "header", "footer", "aside", "form", "noscript"}

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._in_p = False
        self._current: list[str] = []
        self.paragraphs: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in self._SKIP:
            self._skip_depth += 1
        elif tag == "p":
            self._in_p = True
            self._current = []

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP and self._skip_depth > 0:
            self._skip_depth -= 1
        elif tag == "p" and self._in_p:
            text = " ".join(part.strip() for part in self._current if part.strip())
            if text:
                self.paragraphs.append(text)
            self._in_p = False
            self._current = []

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and self._in_p:
            self._current.append(data)


def _meta_content(html: str, key: str) -> str | None:
    patterns = (
        rf'<meta[^>]+(?:property|name)=["\']{re.escape(key)}["\'][^>]+content=["\']([^"\']+)["\']',
        rf'<meta[^>]+content=["\']([^"\']+)["\'][^>]+(?:property|name)=["\']{re.escape(key)}["\']',
    )
    for pattern in patterns:
        match = re.search(pattern, html, re.IGNORECASE)
        if match:
            return match.group(1).strip()
    return None


def _article_title(html: str) -> str:
    og_title = _meta_content(html, "og:title")
    if og_title:
        return og_title
    match = re.search(r"<title[^>]*>(.*?)</title>", html, re.IGNORECASE | re.DOTALL)
    return match.group(1).strip() if match else ""


def _article_date(html: str) -> str | None:
    for key in ("article:published_time", "article:published", "datePublished"):
        value = _meta_content(html, key)
        if value:
            match = re.match(r"(\d{4}-\d{2}-\d{2})", value)
            if match:
                return match.group(1)
    return None


def _normalize_date(value: str | None) -> str | None:
    """Return a leading YYYY-MM-DD from a date/datetime string, else None."""
    if not value:
        return None
    match = re.match(r"(\d{4}-\d{2}-\d{2})", value.strip())
    return match.group(1) if match else None


def _jina_reader(url: str) -> dict | None:
    """Extract clean main-content text via Jina Reader (https://r.jina.ai).

    This is the same engine agent-reach uses for web pages: a free, keyless reader
    that renders JavaScript server-side and returns the readable article body plus
    metadata (title, published time). Far more robust than raw HTML scraping for
    press releases and modern article pages. Returns a normalized dict, or ``None``
    on any failure so the caller falls back to offline extraction.

    Set ``JINA_API_KEY`` for higher rate limits; it works without one.
    """
    reader_url = "https://r.jina.ai/" + url
    headers = {"Accept": "application/json", "X-Return-Format": "markdown"}
    api_key = os.getenv("JINA_API_KEY")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        raw = _http_get(reader_url, timeout=45.0, headers=headers)
        data = json.loads(raw).get("data", {})
    except (IngestionError, json.JSONDecodeError, ValueError, AttributeError):
        return None
    text = str(data.get("content") or "").strip()
    if len(text) < 200:
        return None
    return {
        "text": text,
        "title": str(data.get("title") or "").strip(),
        "publication_date": _normalize_date(data.get("publishedTime")),
        "site_name": "",  # Jina does not expose a publisher name; derive it from title
    }


def _trafilatura_extract(html: str, url: str) -> dict | None:
    """Offline main-content extraction via trafilatura (heuristic, no network, no key).

    Used when Jina Reader is unavailable (offline, rate-limited, or failed). Handles
    most static article/press-release HTML well; it does not render JavaScript.
    Returns a normalized dict, or ``None`` if trafilatura is not installed or finds
    too little text.
    """
    try:
        import trafilatura
    except ImportError:
        return None
    try:
        raw = trafilatura.extract(
            html,
            url=url,
            output_format="json",
            with_metadata=True,
            favor_recall=True,
        )
    except Exception:
        return None
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None
    text = str(data.get("text") or data.get("raw_text") or "").strip()
    if len(text) < 200:
        return None
    return {
        "text": text,
        "title": str(data.get("title") or "").strip(),
        "publication_date": _normalize_date(data.get("date")),
        "site_name": str(data.get("sitename") or "").strip()
        or (_meta_content(html, "og:site_name") or ""),
    }


def _stdlib_extract(html: str) -> dict | None:
    """Last-resort extraction using the stdlib HTML parser (paragraph text only)."""
    parser = _ArticleParser()
    parser.feed(html)
    body = "\n\n".join(parser.paragraphs).strip()
    if len(body) < 200:
        return None
    return {
        "text": body,
        "title": _article_title(html),
        "publication_date": _article_date(html),
        "site_name": _meta_content(html, "og:site_name") or "",
    }


def fetch_article(url: str) -> dict:
    """Fetch and extract readable text from a press release or article URL.

    Tries progressively, best-quality-first:
    1. trafilatura on the raw HTML — clean main-content extraction, offline, fast;
       ideal for static press releases and articles.
    2. Jina Reader (``r.jina.ai``) — renders JavaScript server-side and bypasses many
       plain-GET blocks, so it recovers SPA/JS-only pages and sites that 403 a bare
       request. This is the robustness workhorse (the same engine agent-reach uses).
    3. stdlib paragraph parser — last resort.

    The first extractor that yields enough text wins. Downstream commitment extraction
    is identical regardless of which engine produced the text.
    """
    # Fetch the raw HTML once (best-effort) for the offline extractors; a blocked or
    # failed GET is not fatal because Jina Reader fetches independently.
    html: str | None = None
    try:
        html = _http_get(url).decode("utf-8", errors="replace")
    except IngestionError:
        html = None

    extracted = _trafilatura_extract(html, url) if html is not None else None
    engine = "trafilatura"
    if extracted is None:
        extracted = _jina_reader(url)
        engine = "jina-reader"
    if extracted is None and html is not None:
        extracted = _stdlib_extract(html)
        engine = "stdlib-parser"
    if extracted is None:
        raise IngestionError(
            "Could not extract enough text from the page. It may be paywalled, "
            "login-gated, or an unsupported format. Paste the text manually instead."
        )

    body = extracted["text"]
    title = extracted.get("title") or ""
    # A document's title is its filename or cover heading, not its issuer, so skip the
    # title heuristic entirely for PDFs and let the issuer be read from the body.
    if is_document_source(url, title):
        company_guess = ""
    else:
        company_guess = extracted.get("site_name") or company_from_title(title)
    company = resolve_company(company_guess, body)
    # Search the body (sentence-case, cleaner) before the title (Title-Case headlines
    # over-capture), then let the LLM correct role-before-name cases like "CEO Larry Fink".
    executive = resolve_executive(
        guess_executive(body[:3000], title), body, company
    )
    note = (
        f"Extracted the article body via {engine}. Review the company and "
        "executive; the executive is a best-effort guess from the text."
    )
    if not company:
        # A document title is never a usable issuer, so the only source is the body — and
        # reading it needs a model. Say so rather than returning a silent blank field.
        note = (
            f"Extracted the document body via {engine}, but could not determine the "
            "company. A document's title is its filename, not its issuer, and reading "
            "the issuer from the body needs a configured language model. Enter the "
            "company name before analysing."
        )
    return {
        "transcript": body,
        "company": company or "",
        "executive": executive,
        "title": title,
        "source_type": "article",
        "source_url": url,
        "publication_date": extracted.get("publication_date"),
        "extraction_engine": engine,
        "note": note,
    }


def ingest_url(url: str) -> dict:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise IngestionError("Provide a full http(s) URL.")
    if detect_source_type(url) == "youtube":
        result = fetch_youtube(url)
    else:
        result = fetch_article(url)
    if result.get("publication_date") is None:
        # A sensible default the user can correct; anchors relative deadlines.
        result["publication_date"] = date.today().isoformat()
    return result
