import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm_providers import LLMRequest, MockLLMProvider, OllamaLLMProvider

SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {
            "type": "string",
            "enum": [
                "fulfilled",
                "partially_fulfilled",
                "contradicted",
                "pending",
                "ambiguous",
                "unverifiable",
            ],
        },
        "reasoning": {"type": "string"},
        "confidence": {"type": "number"},
    },
    "required": ["verdict", "reasoning"],
}


class FakeSocket:
    def __init__(self):
        self.timeout = None

    def settimeout(self, timeout):
        self.timeout = timeout


class FakeHTTPResponse:
    def __init__(self, status=200, payload=None):
        self.status = status
        self.payload = payload or {}

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


class FakeHTTPConnection:
    def __init__(self, host, port=None, timeout=None):
        self.host = host
        self.port = port
        self.timeout = timeout
        self.sock = FakeSocket()
        self.request_args = None
        self.closed = False

    def request(self, method, path, body=None, headers=None):
        self.request_args = {
            "method": method,
            "path": path,
            "body": body,
            "headers": headers,
        }

    def getresponse(self):
        return FakeHTTPResponse(
            payload={
                "model": "llama3.1",
                "created_at": "2026-07-18T00:00:00Z",
                "response": json.dumps(
                    {
                        "verdict": "pending",
                        "reasoning": "Valid structured Ollama response.",
                        "confidence": 0.86,
                    }
                ),
                "done": True,
            }
        )

    def close(self):
        self.closed = True


class InvalidJSONConnection(FakeHTTPConnection):
    def getresponse(self):
        return FakeHTTPResponse(
            payload={
                "model": "llama3.1",
                "created_at": "2026-07-18T00:00:00Z",
                "response": "not-json",
                "done": True,
            }
        )


class LLMProviderTests(unittest.TestCase):
    def test_mock_provider_returns_deterministic_fixture_without_http(self):
        provider = MockLLMProvider(
            fixtures={
                "verification": [
                    {
                        "match": "reported $120 million in cash",
                        "response": {
                            "verdict": "fulfilled",
                            "reasoning": "fixture match",
                            "confidence": 0.94,
                        },
                    }
                ],
                "default": {
                    "verdict": "pending",
                    "reasoning": "default fixture",
                    "confidence": 0.72,
                },
            }
        )

        with patch.dict("os.environ", {"APP_MODE": "demo"}, clear=False), patch(
            "llm_providers.http.client.HTTPConnection"
        ) as http_connection:
            response = provider.generate_structured(
                LLMRequest(
                    task="verification",
                    prompt="DemoCorp reported $120 million in cash at quarter end.",
                    json_schema=SCHEMA,
                )
            )

        http_connection.assert_not_called()
        self.assertEqual(response.provider, "mock")
        self.assertEqual(response.model, "demo-fixture-v1")
        self.assertEqual(response.execution_mode, "demo")
        self.assertEqual(response.content["verdict"], "fulfilled")
        self.assertEqual(response.confidence, 0.94)
        self.assertIsNone(response.error)

    def test_ollama_provider_posts_json_schema_and_validates_response(self):
        connection = FakeHTTPConnection("127.0.0.1", 11434, timeout=2)

        with patch.dict("os.environ", {"APP_MODE": "local"}, clear=False), patch(
            "llm_providers.http.client.HTTPConnection", return_value=connection
        ) as http_connection:
            provider = OllamaLLMProvider(
                base_url="http://127.0.0.1:11434",
                model_name="llama3.1",
                connect_timeout=2,
                response_timeout=7,
            )
            response = provider.generate_structured(
                LLMRequest(
                    task="verification",
                    prompt="Return JSON",
                    json_schema=SCHEMA,
                )
            )

        http_connection.assert_called_once_with("127.0.0.1", 11434, timeout=2)
        self.assertEqual(connection.request_args["method"], "POST")
        self.assertEqual(connection.request_args["path"], "/api/generate")
        request_body = json.loads(connection.request_args["body"].decode("utf-8"))
        self.assertEqual(request_body["model"], "llama3.1")
        self.assertEqual(request_body["stream"], False)
        self.assertEqual(request_body["format"], SCHEMA)
        self.assertEqual(connection.sock.timeout, 7)
        self.assertTrue(connection.closed)
        self.assertEqual(response.provider, "ollama")
        self.assertEqual(response.model, "llama3.1")
        self.assertEqual(response.execution_mode, "local")
        self.assertEqual(response.content["verdict"], "pending")
        self.assertEqual(response.confidence, 0.86)
        self.assertIsNone(response.error)

    def test_ollama_provider_reports_invalid_json_without_mock_fallback(self):
        with patch.dict("os.environ", {"APP_MODE": "local"}, clear=False), patch(
            "llm_providers.http.client.HTTPConnection",
            return_value=InvalidJSONConnection("127.0.0.1", 11434, timeout=2),
        ):
            provider = OllamaLLMProvider(
                base_url="http://127.0.0.1:11434",
                model_name="llama3.1",
                connect_timeout=2,
                response_timeout=7,
            )
            response = provider.generate_structured(
                LLMRequest(
                    task="verification",
                    prompt="Return JSON",
                    json_schema=SCHEMA,
                )
            )

        self.assertEqual(response.provider, "ollama")
        self.assertEqual(response.model, "llama3.1")
        self.assertEqual(response.execution_mode, "local")
        self.assertIsNotNone(response.error)
        self.assertIn("No mock fallback was used", response.content["error"])
        self.assertIn("no result was fabricated", response.content["error"])


if __name__ == "__main__":
    unittest.main()
