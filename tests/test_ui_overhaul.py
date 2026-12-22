"""Offline unit tests for the Citizen Rights Guide UI/UX overhaul."""

from __future__ import annotations

import unittest
from dataclasses import dataclass
from datetime import datetime, timezone
from unittest.mock import MagicMock

from app.app import DefaultRAGPipeline, stream_query
from app.ui_helpers import (
    CLIENT_JS_PATH,
    STYLES_PATH,
    SUGGESTED_QUESTIONS,
    build_head_html,
    build_welcome_html,
    chunk_for_progressive_render,
    format_inline_sources_html,
    format_status_html,
    get_suggestion_for_index,
)
from src.llm import (
    AnswerGenerator,
    CitationInfo,
    ContextualQueryRewriter,
    GeminiClient,
    GeminiGenerationError,
    GeneratedAnswer,
    HINDI_DISCLAIMER_NOTE,
    MANDATORY_DISCLAIMER,
    normalize_conversation_history,
)
from src.retrieval.models import RetrievalResponse, RetrievedChunk


@dataclass
class _FakeStreamChunk:
    text: str | None


def _make_chunk(
    section_number: str = "6",
    content: str = "A person desiring information shall make a request in writing.",
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"rti_{section_number}_0",
        document_id="rti_act_2005",
        section_id=f"rti_act_2005_sec_{section_number}",
        content=content,
        chunk_index=0,
        page_number=5,
        language="en",
        chunking_strategy="section_based",
        score=0.78,
        document_title="Right to Information Act, 2005",
        document_date=datetime(2025, 11, 18, tzinfo=timezone.utc),
        act_year=2005,
        source_url="https://www.indiacode.nic.in/handle/123456789/2065",
        section_number=section_number,
        section_title="Request for obtaining information",
    )


class DesignSystemAndSuggestionsTests(unittest.TestCase):
    """Verify modular assets, theme tokens, and pure bilingual suggestions."""

    def test_stylesheet_and_client_js_exist_with_light_dark_and_responsive_rules(self) -> None:
        self.assertTrue(STYLES_PATH.is_file())
        self.assertTrue(CLIENT_JS_PATH.is_file())
        css = STYLES_PATH.read_text(encoding="utf-8")
        self.assertIn(":root", css)
        self.assertIn("html.dark", css)
        self.assertIn("@media (max-width: 960px)", css)
        self.assertIn("@media (max-width: 640px)", css)
        self.assertIn("crg-suggestion-grid", css)
        self.assertIn("crg-send-btn", css)

        head = build_head_html()
        self.assertIn("crgToggleTheme", head)
        self.assertIn("Shift", head)

    def test_six_english_and_six_hindi_suggestions_never_mix_languages(self) -> None:
        en_list = SUGGESTED_QUESTIONS["en"]
        hi_list = SUGGESTED_QUESTIONS["hi"]
        self.assertEqual(len(en_list), 6)
        self.assertEqual(len(hi_list), 6)
        for q in en_list:
            self.assertFalse(any("\u0900" <= ch <= "\u097f" for ch in q))
        for q in hi_list:
            self.assertTrue(any("\u0900" <= ch <= "\u097f" for ch in q))

        self.assertEqual(get_suggestion_for_index("en", 0), "How do I file an RTI application?")
        self.assertEqual(get_suggestion_for_index("hi", 0), "RTI आवेदन कैसे करें?")
        self.assertIsNone(get_suggestion_for_index("en", 9))

    def test_welcome_and_status_localization(self) -> None:
        self.assertIn("How can I help you today?", build_welcome_html("en"))
        self.assertIn("आज मैं आपकी कैसे सहायता कर सकता हूँ?", build_welcome_html("hi"))
        self.assertIn("Understanding your question", format_status_html("understanding", "en"))
        self.assertIn("कानूनी दस्तावेज़ खोजे जा रहे हैं", format_status_html("searching", "hi"))
        self.assertIn("crg-dots", format_status_html("generating", "en"))


class InlineSourcesAndHistoryStripTests(unittest.TestCase):
    """Verify collapsed `<details>` sources, XSS escaping, and history stripping."""

    def test_inline_sources_collapsed_escaped_and_url_safe(self) -> None:
        answer = GeneratedAnswer(
            answer=f"1. Apply under Section 6.\n\n{MANDATORY_DISCLAIMER}",
            language="en",
            citations=[
                CitationInfo(
                    document_title="Right to Information Act, 2005",
                    source_url="javascript:alert(1)",
                    document_date=datetime(2025, 11, 18, tzinfo=timezone.utc),
                    act_year=2005,
                    section_number="6",
                    section_title="Request <script>alert(1)</script>",
                    page_number=5,
                )
            ],
            source_passages=["Original <b>verbatim</b> passage text."],
            passage_labels=["Section 6, Right to Information Act, 2005 (p. 5)"],
            is_refused=False,
        )
        rendered = format_inline_sources_html(answer)
        self.assertIn('<details class="crg-inline-sources">', rendered)
        self.assertNotIn("<details class=\"crg-inline-sources\" open", rendered)
        self.assertNotIn("javascript:", rendered)
        self.assertNotIn("<script>", rendered)
        self.assertIn("&lt;script&gt;", rendered)
        self.assertIn("&lt;b&gt;verbatim&lt;/b&gt;", rendered)

        # Stripped cleanly before sending prior turn back to Gemini.
        history = [
            {"role": "user", "content": "How do I file RTI?"},
            {"role": "assistant", "content": f"1. Apply under Section 6.\n\n{MANDATORY_DISCLAIMER}\n\n{rendered}"},
        ]
        cleaned = normalize_conversation_history(history)
        self.assertEqual(cleaned[1]["content"], "1. Apply under Section 6.")
        self.assertNotIn("crg-inline-sources", cleaned[1]["content"])

    def test_inline_sources_empty_for_refused_answers(self) -> None:
        refused = GeneratedAnswer(
            answer=f"not found in the documents\n\n{MANDATORY_DISCLAIMER}",
            language="en",
            is_refused=True,
            refusal_reason="low_similarity",
        )
        self.assertEqual(format_inline_sources_html(refused), "")


class GeminiStreamAndProgressiveRenderTests(unittest.TestCase):
    """Verify native Gemini `generate_content_stream()` and safe streaming UX."""

    def test_gemini_client_generate_stream_yields_chunks_and_guards_empty(self) -> None:
        fake_sdk = MagicMock()
        fake_sdk.models.generate_content_stream.return_value = iter(
            [_FakeStreamChunk("Hello "), _FakeStreamChunk(None), _FakeStreamChunk("world!")]
        )
        client = GeminiClient(client=fake_sdk, max_retries=1, sleep_fn=lambda _: None)
        chunks = list(client.generate_stream("sys", "user"))
        self.assertEqual(chunks, ["Hello ", "world!"])

        # Empty stream raises GeminiGenerationError.
        fake_sdk.models.generate_content_stream.return_value = iter([_FakeStreamChunk("")])
        with self.assertRaises(GeminiGenerationError):
            list(client.generate_stream("sys", "user"))

    def test_generate_stream_never_retries_mid_stream_after_partial_output(self) -> None:
        def _broken_stream():
            yield _FakeStreamChunk("Partial ")
            raise TimeoutError("stream interrupted")

        fake_sdk = MagicMock()
        fake_sdk.models.generate_content_stream.return_value = _broken_stream()
        sleeps: list[float] = []
        client = GeminiClient(client=fake_sdk, max_retries=3, sleep_fn=sleeps.append)
        with self.assertRaises(GeminiGenerationError):
            list(client.generate_stream("sys", "user"))
        self.assertEqual(sleeps, [])
        self.assertEqual(fake_sdk.models.generate_content_stream.call_count, 1)

    def test_stream_query_stages_validation_accordion_sources_and_no_fake_rewrite(self) -> None:
        retriever = MagicMock()
        retriever.retrieve.return_value = RetrievalResponse(
            query="How do I file an RTI?",
            results=[_make_chunk("6")],
            max_score=0.76,
            threshold=0.68,
            is_refused=False,
        )
        gemini_client = MagicMock()
        gemini_client.model = "gemini-3.5-flash-lite"
        gemini_client.generate_stream.return_value = iter(
            [
                "1. Prepare your written request under **Section 6**. ",
                "2. Submit it electronically or in writing to the CPIO with required details.",
            ]
        )
        pipeline = DefaultRAGPipeline(
            retriever,
            AnswerGenerator(gemini_client=gemini_client),
            query_rewriter=ContextualQueryRewriter(gemini_client=gemini_client),
        )

        # Standalone query -> NO "Understanding your question" stage!
        frames = list(stream_query("How do I file an RTI?", "en", [], pipeline=pipeline))
        status_texts = [
            f[2].get("value", "")
            for f in frames
            if isinstance(f[2], dict) and f[2].get("value")
        ]
        joined_stages = "\n".join(status_texts)
        self.assertNotIn("Understanding your question", joined_stages)
        self.assertIn("Searching legal documents", joined_stages)
        self.assertIn("Generating response", joined_stages)
        self.assertIn("Validating response", joined_stages)

        # Status bar hides & clears once finalized answer is rendered.
        self.assertEqual(frames[-1][2].get("value"), "")
        self.assertFalse(frames[-1][2].get("visible"))

        # User message is plain text (no <p> tags) and assistant message is pure Markdown (no HTML).
        final_messages = frames[-1][0]["value"]
        self.assertEqual(final_messages[0]["role"], "user")
        self.assertEqual(final_messages[0]["content"], "How do I file an RTI?")
        self.assertNotIn("<p>", final_messages[0]["content"])

        final_msg = final_messages[-1]["content"]
        self.assertIn("**Section 6**", final_msg)
        self.assertNotIn("<details", final_msg)
        self.assertNotIn("<div", final_msg)
        self.assertNotIn("<span", final_msg)
        self.assertEqual(final_msg.lower().count(MANDATORY_DISCLAIMER.lower()), 1)

        # Sources live in native collapsed Accordion (index 3), Markdown tabs at 4 & 5.
        self.assertTrue(frames[-1][3].get("visible"))
        self.assertFalse(frames[-1][3].get("open"))
        self.assertIn("Right to Information Act, 2005", frames[-1][4])
        self.assertIn("A person desiring information", frames[-1][5])

        # Composer unlocked at the end (is_busy=False at index 8).
        self.assertFalse(frames[-1][8])

    def test_stream_query_shows_understanding_stage_on_followup(self) -> None:
        retriever = MagicMock()
        retriever.retrieve.return_value = RetrievalResponse(
            query="What if they don't reply?",
            results=[_make_chunk("19", "Any person may prefer an appeal within thirty days.")],
            max_score=0.78,
            threshold=0.68,
            is_refused=False,
        )
        rewrite_client = MagicMock()
        rewrite_client.generate.return_value = "RTI Act appeal if no reply"
        answer_client = MagicMock()
        answer_client.model = "gemini-3.5-flash-lite"
        answer_client.generate_stream.return_value = iter(["1. Appeal under Section 19."])
        pipeline = DefaultRAGPipeline(
            retriever,
            AnswerGenerator(gemini_client=answer_client),
            query_rewriter=ContextualQueryRewriter(gemini_client=rewrite_client),
        )
        history = [
            {"role": "user", "content": "How do I file an RTI?"},
            {"role": "assistant", "content": "1. Apply under Section 6."},
        ]
        frames = list(stream_query("What if they don't reply?", "en", history, pipeline=pipeline))
        status_texts = [
            f[2].get("value", "")
            for f in frames
            if isinstance(f[2], dict) and f[2].get("value")
        ]
        self.assertTrue(any("Understanding your question" in t for t in status_texts))
        # No HTML indicator leaked into chatbot messages.
        for frame in frames:
            for msg in frame[0]["value"]:
                self.assertNotIn("crg-status-indicator", msg["content"])
        self.assertFalse(frames[-1][8])

    def test_stream_query_handles_errors_busy_guard_and_hi_disclaimer(self) -> None:
        # Busy guard ignores duplicate overlapping submit.
        busy_frames = list(stream_query("Question", "en", [], is_busy=True))
        self.assertEqual(len(busy_frames), 1)
        self.assertTrue(busy_frames[0][8])

        # Error during stream restores composer with safe rate-limit message & hides sources/status.
        err_pipeline = MagicMock()
        err_pipeline.answer.side_effect = RuntimeError("429 RateLimitError SECRET_KEY")
        err_frames = list(stream_query("RTI fee", "hi", [], pipeline=err_pipeline))
        final_err = err_frames[-1][0]["value"][-1]["content"]
        self.assertIn("rate limit", final_err)
        self.assertNotIn("SECRET_KEY", final_err)
        self.assertEqual(final_err.count(HINDI_DISCLAIMER_NOTE), 1)
        self.assertEqual(final_err.lower().count(MANDATORY_DISCLAIMER.lower()), 1)
        self.assertFalse(err_frames[-1][2].get("visible"))
        self.assertFalse(err_frames[-1][3].get("visible"))
        self.assertFalse(err_frames[-1][8])

        # Progressive chunker produces non-empty cumulative frames.
        chunks = chunk_for_progressive_render("word " * 25, words_per_chunk=10)
        self.assertGreaterEqual(len(chunks), 3)
        self.assertTrue(chunks[-1].startswith(chunks[0]))


if __name__ == "__main__":
    unittest.main()
