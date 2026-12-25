import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from fastapi import HTTPException
from langchain_google_genai._common import GoogleGenerativeAIError
from google.genai.errors import ClientError

import main
from main import (
    captions_to_documents,
    extract_video_id,
    gemini_http_exception,
    response_to_text,
)


class ExtractVideoIdTests(unittest.TestCase):
    def test_supported_youtube_urls(self) -> None:
        for url in (
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "https://youtu.be/dQw4w9WgXcQ?t=42",
            "https://youtube.com/shorts/dQw4w9WgXcQ",
            "https://youtube.com/embed/dQw4w9WgXcQ",
        ):
            with self.subTest(url=url):
                self.assertEqual(extract_video_id(url), "dQw4w9WgXcQ")

    def test_rejects_non_youtube_urls(self) -> None:
        for url in (
            "https://example.com/watch?v=dQw4w9WgXcQ",
            "https://youtube.com.evil.test/watch?v=dQw4w9WgXcQ",
            "not a url",
        ):
            with self.subTest(url=url):
                with self.assertRaises(HTTPException):
                    extract_video_id(url)


class CaptionChunkTests(unittest.TestCase):
    def test_chunks_keep_timestamps_and_source_ranges(self) -> None:
        captions = [
            main.CaptionSegment(text="First line", start=0.5, duration=1.5),
            main.CaptionSegment(text="Second line", start=2.0, duration=2.0),
        ]

        documents = captions_to_documents(captions)

        self.assertEqual(len(documents), 1)
        self.assertIn("[00:00] First line", documents[0].page_content)
        self.assertIn("[00:02] Second line", documents[0].page_content)
        self.assertEqual(documents[0].metadata["start_seconds"], 0.5)
        self.assertEqual(documents[0].metadata["end_seconds"], 4.0)

    def test_skips_empty_captions(self) -> None:
        documents = captions_to_documents(
            [main.CaptionSegment(text=" \n ", start=0.0, duration=1.0)]
        )

        self.assertEqual(documents, [])


class SupadataTranscriptTests(unittest.TestCase):
    def test_requests_native_captions_and_polls_async_jobs(self) -> None:
        initial_response = SimpleNamespace(
            status_code=202,
            is_error=False,
            json=lambda: {"jobId": "job-1"},
        )
        completed_response = SimpleNamespace(
            status_code=200,
            is_error=False,
            json=lambda: {"status": "completed", "content": []},
        )
        client = MagicMock()
        client.__enter__.return_value = client
        client.get.side_effect = [initial_response, completed_response]

        with (
            patch.dict(main.os.environ, {"SUPADATA_API_KEY": "test-key"}),
            patch("main.httpx.Client", return_value=client) as client_factory,
            patch("main.time.sleep"),
        ):
            result = main.fetch_supadata_transcript(
                "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
            )

        self.assertEqual(result, {"status": "completed", "content": []})
        self.assertEqual(
            client_factory.call_args.kwargs["headers"],
            {"x-api-key": "test-key"},
        )
        self.assertEqual(
            client.get.call_args_list[0].kwargs["params"],
            {
                "url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                "lang": "en",
                "mode": "native",
            },
        )
        self.assertEqual(
            client.get.call_args_list[1].args[0],
            "https://api.supadata.ai/v1/transcript/job-1",
        )

    def test_converts_provider_offsets_into_timestamped_documents(self) -> None:
        documents = main.supadata_payload_to_documents(
            {
                "lang": "en",
                "content": [
                    {"text": "The ocean is blue.", "offset": 12_000, "duration": 2_000},
                    {"text": "The moon is bright.", "offset": 64_000, "duration": 2_500},
                ],
            }
        )

        self.assertEqual(len(documents), 1)
        self.assertIn("[00:12] The ocean is blue.", documents[0].page_content)
        self.assertIn("[01:04] The moon is bright.", documents[0].page_content)
        self.assertEqual(documents[0].metadata["start_seconds"], 12.0)
        self.assertEqual(documents[0].metadata["end_seconds"], 66.5)

    def test_rejects_invalid_provider_segments(self) -> None:
        with self.assertRaises(HTTPException) as raised:
            main.supadata_payload_to_documents(
                {"content": [{"text": "Missing timing"}]}
            )

        self.assertEqual(raised.exception.status_code, 502)

    def test_reuses_transcript_cache_without_another_provider_request(self) -> None:
        payload = {
            "lang": "en",
            "content": [
                {"text": "The ocean is blue.", "offset": 12_000, "duration": 2_000}
            ],
        }
        with TemporaryDirectory() as directory:
            with (
                patch("main.CACHE_DIRECTORY", Path(directory)),
                patch(
                    "main.fetch_supadata_transcript",
                    Mock(return_value=payload),
                ) as fetch_transcript,
            ):
                first = main.load_video_transcript("dQw4w9WgXcQ")
                second = main.load_video_transcript("dQw4w9WgXcQ")

        self.assertEqual(fetch_transcript.call_count, 1)
        self.assertEqual(first, second)
        self.assertEqual(first[1], "English")


class LocalRetrievalTests(unittest.TestCase):
    def test_retrieves_matching_chunks_without_external_embeddings(self) -> None:
        documents = [
            main.Document(
                page_content="[00:01] The speaker discusses ocean currents.",
                metadata={"start_seconds": 1.0, "end_seconds": 5.0},
            ),
            main.Document(
                page_content="[00:10] The moon appears bright at night.",
                metadata={"start_seconds": 10.0, "end_seconds": 15.0},
            ),
        ]
        index = main.BM25Okapi(
            [main.tokenize(document.page_content) for document in documents]
        )

        results = main.retrieve_documents("Tell me about ocean currents", documents, index)

        self.assertEqual(results, [documents[0]])

    def test_returns_no_chunks_when_query_has_no_matching_terms(self) -> None:
        documents = [
            main.Document(
                page_content="[00:01] The speaker discusses ocean currents.",
                metadata={"start_seconds": 1.0, "end_seconds": 5.0},
            )
        ]
        index = main.BM25Okapi(
            [main.tokenize(document.page_content) for document in documents]
        )

        self.assertEqual(
            main.retrieve_documents("Zyzzyva quokka", documents, index),
            [],
        )


class ResponseToTextTests(unittest.TestCase):
    def test_accepts_plain_text(self) -> None:
        self.assertEqual(response_to_text("A plain-text answer."), "A plain-text answer.")

    def test_extracts_text_from_gemini_content_blocks(self) -> None:
        content = [
            {"type": "text", "text": "First sentence.", "extras": {}},
            {"type": "image", "extras": {}},
            {"type": "text", "text": "Second sentence.", "extras": {}},
        ]

        self.assertEqual(
            response_to_text(content),
            "First sentence.\nSecond sentence.",
        )

    def test_rejects_content_without_text(self) -> None:
        with self.assertRaises(HTTPException):
            response_to_text([{"type": "image", "extras": {}}])


class GeminiErrorTests(unittest.TestCase):
    def test_translates_quota_errors_and_preserves_retry_delay(self) -> None:
        provider_error = ClientError(
            429,
            {
                "error": {
                    "code": 429,
                    "message": "Quota exceeded. Please retry in 26.5s.",
                    "status": "RESOURCE_EXHAUSTED",
                }
            },
        )
        error = GoogleGenerativeAIError("Embedding failed")
        error.__cause__ = provider_error

        translated = gemini_http_exception(error, "embed this transcript")

        self.assertEqual(translated.status_code, 429)
        self.assertEqual(translated.headers, {"Retry-After": "27"})
        self.assertIn("retry in about 27 seconds", translated.detail)
        self.assertIn("aistudio.google.com/rate-limit", translated.detail)

    def test_translates_other_provider_errors_without_exposing_details(self) -> None:
        error = GoogleGenerativeAIError("internal provider details")

        translated = gemini_http_exception(error, "answer this question")

        self.assertEqual(translated.status_code, 502)
        self.assertNotIn("internal provider details", translated.detail)


class RagFlowTests(unittest.TestCase):
    def test_ingest_retrieves_transcript_context_for_answer(self) -> None:
        prompted_messages: list[object] = []

        class FakeChat:
            @staticmethod
            def invoke(messages: object) -> SimpleNamespace:
                prompted_messages.extend(messages)
                return SimpleNamespace(
                    content=[
                        {
                            "type": "text",
                            "text": "The transcript says the ocean is blue.",
                            "extras": {},
                        }
                    ]
                )

        documents = [
            main.Document(
                page_content="[00:12] The ocean is blue.",
                metadata={"start_seconds": 12.0, "end_seconds": 14.0},
            )
        ]
        with (
            patch("main.load_video_transcript", return_value=(documents, "en")),
            patch("main.require_api_key", return_value="test-key"),
            patch("main.ChatGoogleGenerativeAI", return_value=FakeChat()),
        ):
            video = main.ingest_video(
                main.IngestRequest(url="https://youtu.be/dQw4w9WgXcQ")
            )
            result = main.ask_question(
                main.AskRequest(
                    session_id=str(video["session_id"]),
                    question="What color is the ocean?",
                )
            )
            main.SESSIONS.pop(str(video["session_id"]), None)

        self.assertIn("[00:12] The ocean is blue.", str(prompted_messages))
        self.assertEqual(result["answer"], "The transcript says the ocean is blue.")
        self.assertEqual(result["sources"][0]["timestamp"], "00:12")
        self.assertIn("&t=12s", result["sources"][0]["url"])


if __name__ == "__main__":
    unittest.main()
