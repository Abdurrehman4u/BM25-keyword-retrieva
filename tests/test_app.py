import json
import unittest
from unittest.mock import patch

from app.rag import BM25Index, GROQ_URL, answer_with_groq, extract_chunks
from app.config import settings
from fastapi.testclient import TestClient
from app.main import app


class BM25Tests(unittest.TestCase):
    def test_bm25_prefers_matching_passage(self):
        index = BM25Index([
            {"page": 1, "text": "risk treatment risk assessment information security"},
            {"page": 2, "text": "office locations and employee badges"},
        ])
        self.assertEqual(index.search("risk assessment")[0]["page"], 1)

    def test_supplied_iso_pdf_extracts_and_retrieves(self):
        chunks = extract_chunks(settings.pdf_path)
        hits = BM25Index(chunks).search("information security risk assessment")
        self.assertTrue(chunks)
        self.assertTrue(hits)
        self.assertGreater(hits[0]["page"], 0)

    def test_groq_request_uses_chat_completions_api(self):
        class FakeResponse:
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def read(self): return b'{"choices":[{"message":{"content":"Grounded answer [p. 4]."}}]}'

        with patch("app.rag.urlopen", return_value=FakeResponse()) as send:
            answer = answer_with_groq("Question", [{"page": 4, "text": "Evidence"}], "test-key", "test-model")
        request = send.call_args.args[0]
        self.assertEqual(request.full_url, GROQ_URL)
        self.assertEqual(json.loads(request.data)["model"], "test-model")
        self.assertEqual(answer, "Grounded answer [p. 4].")

    def test_fastapi_health_and_query_routes(self):
        with TestClient(app) as client:
            health = client.get("/health")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.json()["approach"], "BM25 lexical")
            with patch("app.main.answer_with_groq", return_value="Supported answer [p. 4]."):
                response = client.post("/query", json={"query": "risk assessment"})
            self.assertEqual(response.status_code, 200)
            self.assertIn("[p. 4]", response.json()["answer"])
            self.assertTrue(response.json()["sources"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
