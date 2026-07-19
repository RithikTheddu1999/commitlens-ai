import json
import os
import sys
import unittest
from pathlib import Path

os.environ["APP_MODE"] = "demo"
os.environ["LLM_PROVIDER"] = "mock"
os.environ.pop("ENABLE_URL_INGESTION", None)
os.environ["SQLITE_DB_PATH"] = "/tmp/commitlens_url_ingestion_test.db"

db_path = Path(os.environ["SQLITE_DB_PATH"])
if db_path.exists():
    db_path.unlink()

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import HTTPException

import main
import url_ingestion
from structures import UrlIngestRequest
from url_ingestion import (
    IngestionError,
    company_from_title,
    detect_source_type,
    fetch_article,
    guess_executive,
    youtube_video_id,
)

ARTICLE_HTML = (
    "<html><head><title>Acme reports strong quarter</title>"
    "<meta property='og:site_name' content='Acme Corp'>"
    "<meta property='article:published_time' content='2026-05-01T10:00:00Z'></head>"
    "<body><script>var x=1;</script><style>.a{color:red}</style>"
    "<p>We expect revenue to grow at least 20 percent by the end of fiscal 2026, "
    "the company told investors on Thursday, reaffirming its prior guidance to the "
    "market and analysts covering the stock.</p>"
    "<p>The chief financial officer added that net debt would fall below 500 million "
    "dollars by the fourth quarter of 2026.</p></body></html>"
)


class UrlParsingTests(unittest.TestCase):
    def test_youtube_video_id_variants(self):
        self.assertEqual(
            youtube_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=5"),
            "dQw4w9WgXcQ",
        )
        self.assertEqual(youtube_video_id("https://youtu.be/dQw4w9WgXcQ"), "dQw4w9WgXcQ")
        self.assertEqual(
            youtube_video_id("https://www.youtube.com/shorts/abc123XYZ"), "abc123XYZ"
        )
        self.assertIsNone(youtube_video_id("https://example.com/watch?v=x"))

    def test_detect_source_type(self):
        self.assertEqual(detect_source_type("https://youtu.be/x"), "youtube")
        self.assertEqual(detect_source_type("https://www.youtube.com/watch?v=x"), "youtube")
        self.assertEqual(detect_source_type("https://www.reuters.com/a"), "article")

    def test_guess_executive(self):
        # "<Name> breaks down ..." (BlackRock-style description)
        self.assertEqual(
            guess_executive("BlackRock Bottom Line", "Jaime Magyera breaks down how to plan"),
            "Jaime Magyera",
        )
        # "<Name>, <Role> ..."
        self.assertEqual(
            guess_executive("Jane Doe, Chief Financial Officer, discusses guidance"),
            "Jane Doe",
        )
        # Nothing to find
        self.assertEqual(guess_executive("Quarterly results webcast"), "")
        # Role-before-name ("CEO Larry Fink"), and NOT the mid-word "Rock Inc." from
        # "BlackRock Inc." (regression: Yahoo Finance article gave executive "Rock Inc.").
        self.assertEqual(
            guess_executive(
                "warnings from BlackRock Inc. CEO Larry Fink about power demand"
            ),
            "Larry Fink",
        )

    def test_publishers_are_treated_as_non_issuers(self):
        # A news aggregator's site name is the publisher, not the subject company, so it
        # must be flagged generic to trigger LLM issuer detection from the body.
        from commitment_extraction import looks_generic_company

        self.assertTrue(looks_generic_company("Yahoo Finance"))
        self.assertTrue(looks_generic_company("Benzinga"))
        self.assertFalse(looks_generic_company("BlackRock"))

    def test_company_from_title(self):
        self.assertEqual(
            company_from_title("Acme Corp Q2 2026 Earnings Call"), "Acme Corp"
        )
        self.assertEqual(
            company_from_title("Northwind Retail — Investor Day 2026"), "Northwind Retail"
        )

    def test_company_from_title_returns_empty_when_title_has_no_company_prefix(self):
        # A title that opens with a cut marker has no company prefix to take. Returning
        # the whole title would pass a document heading off as an issuer.
        self.assertEqual(
            company_from_title("Q2 2025 Acme Companies Inc Earnings Call on August 20"),
            "",
        )
        self.assertEqual(company_from_title("Earnings Call Transcript"), "")

    def test_document_sources_are_detected(self):
        # A document's title is a filename or cover heading, so the title heuristic must
        # be skipped for it and the issuer read from the body instead.
        self.assertTrue(
            url_ingestion.is_document_source("https://example.com/a/ACME-Investor-Day.pdf")
        )
        self.assertTrue(
            url_ingestion.is_document_source("https://example.com/f?x=1", "Q4 Release.docx")
        )
        self.assertFalse(
            url_ingestion.is_document_source("https://example.com/investor-relations/letter")
        )

    def test_document_headings_are_treated_as_non_issuers(self):
        # Every one of these was observed standing in for a real issuer when ingesting
        # public PDFs. Each must be flagged generic so LLM issuer detection runs.
        from commitment_extraction import looks_generic_company

        for name in (
            "BLK",
            "BLK 4Q24",
            "ICM",
            "the",
            "management",
            "Our Growing Together strategy",
            "PowerPoint Presentation",
            "Weekly market commentary",
            "Q2 2025 Acme Companies Inc Earnings Call on August 20, 2025 / 1:00PM",
        ):
            with self.subTest(name=name):
                self.assertTrue(looks_generic_company(name))

    def test_real_company_names_are_not_flagged_generic(self):
        from commitment_extraction import looks_generic_company

        for name in (
            "BlackRock",
            "Walmart",
            "Ahold Delhaize",
            "The Home Depot",
            "Target Corporation",
            "Lowe's Companies Inc",
            "Asteria Commerce Group",
            "Procter & Gamble",
        ):
            with self.subTest(name=name):
                self.assertFalse(looks_generic_company(name))

    def test_fetch_article_extracts_text_and_metadata(self):
        # trafilatura (the offline first-choice extractor) handles this static HTML,
        # so no network reader is needed. Jina is never reached.
        original = url_ingestion._http_get
        url_ingestion._http_get = lambda url, timeout=15.0, headers=None: ARTICLE_HTML.encode()
        try:
            result = fetch_article("https://example.com/story")
        finally:
            url_ingestion._http_get = original
        self.assertEqual(result["company"], "Acme Corp")
        self.assertEqual(result["publication_date"], "2026-05-01")
        self.assertEqual(result["source_type"], "article")
        self.assertEqual(result["extraction_engine"], "trafilatura")
        self.assertIn("revenue to grow at least 20 percent", result["transcript"])
        self.assertNotIn("var x", result["transcript"])

    def test_fetch_article_rejects_thin_pages(self):
        # Thin HTML defeats every extractor (trafilatura, Jina JSON parse, stdlib).
        original = url_ingestion._http_get
        url_ingestion._http_get = (
            lambda url, timeout=15.0, headers=None: b"<html><body><p>Hi.</p></body></html>"
        )
        try:
            with self.assertRaises(IngestionError):
                fetch_article("https://example.com/paywall")
        finally:
            url_ingestion._http_get = original

    def test_fetch_article_falls_back_to_jina_for_js_pages(self):
        # A JS-only page: the raw HTML has no readable body, so trafilatura/stdlib come
        # up short and the Jina Reader path (r.jina.ai, returning clean JSON) recovers it.
        js_shell = b"<html><body><div id='root'></div></body></html>"
        jina_payload = json.dumps(
            {
                "data": {
                    "title": "Northwind Retail raises full-year guidance",
                    "content": (
                        "Northwind Retail said it now expects same-store sales to grow "
                        "at least 8 percent by the end of fiscal 2026, up from prior "
                        "guidance. The chief executive added that free cash flow would "
                        "exceed 1 billion dollars for the full year."
                    ),
                    "publishedTime": "2026-03-15T08:00:00Z",
                }
            }
        ).encode()

        def fake_get(url, timeout=15.0, headers=None):
            return jina_payload if "r.jina.ai" in url else js_shell

        original = url_ingestion._http_get
        url_ingestion._http_get = fake_get
        try:
            result = fetch_article("https://example.com/spa-article")
        finally:
            url_ingestion._http_get = original
        self.assertEqual(result["extraction_engine"], "jina-reader")
        self.assertEqual(result["publication_date"], "2026-03-15")
        self.assertIn("same-store sales to grow", result["transcript"])


class UrlIngestionEndpointTests(unittest.TestCase):
    def tearDown(self):
        os.environ.pop("ENABLE_URL_INGESTION", None)

    def test_disabled_by_default_returns_403(self):
        os.environ.pop("ENABLE_URL_INGESTION", None)
        with self.assertRaises(HTTPException) as ctx:
            main.ingest_from_url(UrlIngestRequest(url="https://youtu.be/x"))
        self.assertEqual(ctx.exception.status_code, 403)

    def test_enabled_returns_ingested_payload(self):
        os.environ["ENABLE_URL_INGESTION"] = "1"
        original = main.ingest_url
        main.ingest_url = lambda url: {
            "transcript": "We plan to open 150 stores by 2026.",
            "company": "Acme Corp",
            "title": "Acme Corp Earnings",
            "source_type": "youtube",
            "source_url": url,
            "publication_date": "2026-01-01",
            "note": "stub",
        }
        try:
            result = main.ingest_from_url(UrlIngestRequest(url="https://youtu.be/x"))
        finally:
            main.ingest_url = original
        self.assertEqual(result["company"], "Acme Corp")
        self.assertEqual(result["source_type"], "youtube")

    def test_enabled_ingestion_error_returns_422(self):
        os.environ["ENABLE_URL_INGESTION"] = "1"
        original = main.ingest_url

        def _raise(url):
            raise IngestionError("no captions")

        main.ingest_url = _raise
        try:
            with self.assertRaises(HTTPException) as ctx:
                main.ingest_from_url(UrlIngestRequest(url="https://youtu.be/x"))
        finally:
            main.ingest_url = original
        self.assertEqual(ctx.exception.status_code, 422)


if __name__ == "__main__":
    unittest.main()
