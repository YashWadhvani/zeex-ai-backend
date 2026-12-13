"""Tests for SpeechRecognition STT and google-genai Gemini analysis integration."""

import os
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import speech_recognition as sr

from app.core.config import Settings
from app.core.exceptions import AIServiceError, ConfigurationError
from app.models.schemas import (
    ChecklistStatus,
    CoachingPriority,
    CoachingStrength,
    CombinedVisitAnalysisResponse,
    ConversationIntelligenceData,
    GeminiChecklistAssessment,
    GeminiCoachingRecommendation,
    GeminiCoachingResponse,
    GeminiConversationAnalysisResponse,
    SegmentSpeakerAttribution,
    SpeakerRole,
    TranscriptData,
    TranscriptSegment,
)
from app.services.ai_analysis_service import AIAnalysisService
from app.services.audio_service import ValidatedAudio
from app.services.checklist_service import ChecklistService
from app.services.gemini_client import GeminiClientWrapper
from app.services.transcription_service import TranscriptionService
from tests.conftest import make_valid_wav_bytes


def test_missing_gemini_key_raises_configuration_error() -> None:
    settings = Settings(gemini_api_key="your_gemini_api_key_here")
    wrapper = GeminiClientWrapper(settings=settings)

    with pytest.raises(ConfigurationError) as exc_info:
        wrapper.generate_structured(
            contents="hello",
            response_schema=GeminiConversationAnalysisResponse,
        )
    assert exc_info.value.status_code == 503
    assert exc_info.value.error_code == "GEMINI_NOT_CONFIGURED"


def test_speech_recognition_transcribes_wav_with_timestamps_and_duration() -> None:
    mock_recognizer = MagicMock(spec=sr.Recognizer)
    mock_recognizer.record.side_effect = [
        sr.AudioData(b"\x01\x00" * 1600, 8000, 2),
        sr.AudioData(b"\x02\x00" * 1600, 8000, 2),
    ]
    mock_recognizer.recognize_google.side_effect = [
        {"alternative": [{"transcript": "Hello, how are syrup sales moving?", "confidence": 0.92}]},
        {"alternative": [{"transcript": "Very well, need 10 more packs.", "confidence": 0.89}]},
    ]

    settings = Settings(stt_language="en-IN", stt_chunk_seconds=5)
    service = TranscriptionService(settings=settings, recognizer=mock_recognizer)

    # 6 seconds of silent PCM WAV so 2 chunks of <=5s are processed
    wav_bytes = make_valid_wav_bytes(duration_ms=6000)
    audio = ValidatedAudio(
        filename="visit_sample.wav",
        audio_format="wav",
        mime_type="audio/wav",
        size_bytes=len(wav_bytes),
        content=wav_bytes,
    )

    result = service.transcribe(audio)
    assert result.primary_language == "English"
    assert result.audio_duration_seconds == 6.0
    assert result.stt_engine_used == "speech_recognition:google_web_speech(en-IN)"
    assert result.timestamps_preserved is True
    assert result.speaker_identification_feasible is False
    assert result.needs_human_review is False
    assert len(result.segments) == 2
    assert result.segments[0].start_timestamp == "00:00"
    assert result.segments[0].end_timestamp == "00:05"
    assert result.segments[0].confidence_score == 0.92
    assert result.segments[1].start_timestamp == "00:05"
    assert result.segments[1].end_timestamp == "00:06"
    assert result.segments[0].text == "Hello, how are syrup sales moving?"


def test_speech_recognition_handles_silence_without_fabricating_speech() -> None:
    mock_recognizer = MagicMock(spec=sr.Recognizer)
    mock_recognizer.record.return_value = sr.AudioData(b"\x00\x00" * 800, 8000, 2)
    mock_recognizer.recognize_google.side_effect = sr.UnknownValueError()

    settings = Settings(stt_language="en-IN", stt_chunk_seconds=30)
    service = TranscriptionService(settings=settings, recognizer=mock_recognizer)
    wav_bytes = make_valid_wav_bytes(duration_ms=500)
    audio = ValidatedAudio(
        filename="silent.wav",
        audio_format="wav",
        mime_type="audio/wav",
        size_bytes=len(wav_bytes),
        content=wav_bytes,
    )

    result = service.transcribe(audio)
    assert result.segments == []
    assert result.full_transcript == "[no intelligible speech detected]"
    assert result.timestamps_preserved is False
    assert result.needs_human_review is True


def test_speech_recognition_flags_low_confidence_without_altering_text() -> None:
    mock_recognizer = MagicMock(spec=sr.Recognizer)
    mock_recognizer.record.side_effect = [
        sr.AudioData(b"\x01\x00" * 1600, 8000, 2),
        sr.AudioData(b"\x02\x00" * 1600, 8000, 2),
    ]
    mock_recognizer.recognize_google.side_effect = [
        {
            "alternative": [
                {
                    "transcript": "I think Parasip 650 I have 18 steps left",
                    "confidence": 0.51,
                }
            ]
        },
        sr.UnknownValueError(),
    ]

    settings = Settings(stt_language="en-IN", stt_chunk_seconds=5)
    service = TranscriptionService(settings=settings, recognizer=mock_recognizer)
    wav_bytes = make_valid_wav_bytes(duration_ms=6000)
    audio = ValidatedAudio(
        filename="uncertain.wav",
        audio_format="wav",
        mime_type="audio/wav",
        size_bytes=len(wav_bytes),
        content=wav_bytes,
    )

    result = service.transcribe(audio)
    # Verbatim text must NEVER be silently rewritten
    assert result.segments[0].text == "I think Parasip 650 I have 18 steps left"
    assert result.segments[0].is_uncertain is True
    assert result.segments[0].confidence_score == 0.51
    assert result.segments[1].text == "[inaudible]"
    assert result.segments[1].is_uncertain is True
    assert result.needs_human_review is True
    assert len(result.review_reasons) >= 1


def test_speech_recognition_request_error_maps_to_502() -> None:
    mock_recognizer = MagicMock(spec=sr.Recognizer)
    mock_recognizer.record.return_value = sr.AudioData(b"\x00\x00" * 800, 8000, 2)
    mock_recognizer.recognize_google.side_effect = sr.RequestError("network timeout")

    service = TranscriptionService(recognizer=mock_recognizer)
    wav_bytes = make_valid_wav_bytes(duration_ms=500)
    audio = ValidatedAudio(
        filename="timeout.wav",
        audio_format="wav",
        mime_type="audio/wav",
        size_bytes=len(wav_bytes),
        content=wav_bytes,
    )

    with pytest.raises(AIServiceError) as exc_info:
        service.transcribe(audio)
    assert exc_info.value.status_code == 502
    assert exc_info.value.error_code == "STT_REQUEST_ERROR"


def test_ai_analysis_receives_transcript_and_applies_speaker_labels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(gemini_api_key="fake-test-key", gemini_model="gemini-2.5-flash")
    mock_sdk_client = MagicMock()

    checklist_activities = ChecklistService().activities
    expected_response = GeminiConversationAnalysisResponse(
        speaker_attributions=[
            SegmentSpeakerAttribution(
                segment_index=0,
                speaker=SpeakerRole.REPRESENTATIVE,
                speaker_confidence_note="Asking about store stock",
            ),
            SegmentSpeakerAttribution(
                segment_index=1,
                speaker=SpeakerRole.RETAILER,
                speaker_confidence_note="Reporting shelf stock",
            ),
        ],
        conversation_intelligence=ConversationIntelligenceData(),
        checklist_assessments=[
            GeminiChecklistAssessment(
                activity_id="stock_availability",
                status=ChecklistStatus.COVERED_AND_ANSWERED,
                evidence="[00:05] We have 2 boxes left.",
                rationale="Stock checked and answered.",
            )
        ],
    )
    mock_sdk_client.models.generate_content.return_value = SimpleNamespace(
        parsed=expected_response,
        text=expected_response.model_dump_json(),
    )
    monkeypatch.setattr("app.services.gemini_client.genai.Client", lambda api_key: mock_sdk_client)

    stt_transcript = TranscriptData(
        primary_language="English",
        secondary_languages=[],
        speaker_identification_feasible=False,
        timestamps_preserved=True,
        segments=[
            TranscriptSegment(
                speaker=SpeakerRole.UNKNOWN,
                start_timestamp="00:00",
                end_timestamp="00:04",
                text="How much stock do you have left?",
            ),
            TranscriptSegment(
                speaker=SpeakerRole.UNKNOWN,
                start_timestamp="00:05",
                end_timestamp="00:08",
                text="We have 2 boxes left.",
            ),
        ],
        full_transcript="[00:00] How much stock do you have left?\n[00:05] We have 2 boxes left.",
        audio_filename="visit.wav",
        audio_format="wav",
    )

    service = AIAnalysisService(gemini_client=GeminiClientWrapper(settings=settings))
    analysis = service.analyze_conversation(stt_transcript, checklist_activities)

    assert len(analysis.checklist_assessments) == 10
    mock_sdk_client.models.generate_content.assert_called_once()

    enriched = service.apply_speaker_attributions(stt_transcript, analysis.speaker_attributions)
    assert enriched.speaker_identification_feasible is True
    assert enriched.segments[0].speaker == SpeakerRole.REPRESENTATIVE
    assert enriched.segments[1].speaker == SpeakerRole.RETAILER
    assert enriched.segments[0].text == "How much stock do you have left?"
    assert enriched.segments[0].start_timestamp == "00:00"


def test_gemini_404_auto_discovers_active_model(monkeypatch: pytest.MonkeyPatch) -> None:
    from google.genai.errors import APIError

    class FakeNotFoundError(APIError):
        def __init__(self) -> None:
            Exception.__init__(self, "404 NOT_FOUND")
            self.code = 404

    settings = Settings(gemini_api_key="fake-404-fallback-key", gemini_model="gemini-retired-model")
    mock_sdk_client = MagicMock()
    expected_response = GeminiConversationAnalysisResponse(
        speaker_attributions=[],
        conversation_intelligence=ConversationIntelligenceData(),
        checklist_assessments=[],
    )

    def _side_effect(*, model: str, contents, config):
        if model == "gemini-retired-model":
            raise FakeNotFoundError()
        assert model == "gemini-3.5-flash"
        return SimpleNamespace(
            parsed=expected_response,
            text=expected_response.model_dump_json(),
        )

    mock_sdk_client.models.generate_content.side_effect = _side_effect
    mock_sdk_client.models.list.return_value = [
        SimpleNamespace(
            name="models/gemini-embedding-001",
            supported_actions=["embedContent"],
        ),
        SimpleNamespace(
            name="models/gemini-3.5-flash",
            supported_actions=["generateContent"],
        ),
    ]
    monkeypatch.setattr("app.services.gemini_client.genai.Client", lambda api_key: mock_sdk_client)

    wrapper = GeminiClientWrapper(settings=settings)
    result = wrapper.generate_structured(
        contents="test prompt",
        response_schema=GeminiConversationAnalysisResponse,
    )
    assert isinstance(result, GeminiConversationAnalysisResponse)
    assert mock_sdk_client.models.generate_content.call_count == 2


def test_gemini_retries_transient_503_and_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    from google.genai.errors import APIError

    class Fake503Error(APIError):
        def __init__(self) -> None:
            Exception.__init__(self, "503 Service Unavailable")
            self.code = 503

    settings = Settings(gemini_api_key="fake-503-retry-key", gemini_model="gemini-3.6-flash")
    mock_sdk_client = MagicMock()
    expected_response = GeminiConversationAnalysisResponse(
        speaker_attributions=[],
        conversation_intelligence=ConversationIntelligenceData(),
        checklist_assessments=[],
    )
    attempts = {"count": 0}

    def _side_effect(*, model: str, contents, config):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise Fake503Error()
        return SimpleNamespace(
            parsed=expected_response,
            text=expected_response.model_dump_json(),
        )

    mock_sdk_client.models.generate_content.side_effect = _side_effect
    monkeypatch.setattr("app.services.gemini_client.genai.Client", lambda api_key: mock_sdk_client)
    monkeypatch.setattr("app.services.gemini_client.time.sleep", lambda _: None)

    wrapper = GeminiClientWrapper(settings=settings)
    result = wrapper.generate_structured(
        contents="test prompt",
        response_schema=GeminiConversationAnalysisResponse,
    )
    assert isinstance(result, GeminiConversationAnalysisResponse)
    assert attempts["count"] == 2


def test_gemini_config_applies_low_latency_thinking_settings() -> None:
    from app.services.gemini_client import _build_model_config

    cfg_25 = _build_model_config({"temperature": 0.1}, "gemini-2.5-flash")
    assert cfg_25["thinking_config"] == {"thinking_budget": 0}
    assert cfg_25["http_options"] == {"timeout": 25_000}

    cfg_36 = _build_model_config({"temperature": 0.1}, "gemini-3.6-flash")
    assert cfg_36["thinking_config"] == {"thinking_level": "minimal"}


def test_gemini_fails_over_to_alternate_model_on_503(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from google.genai.errors import APIError

    class Fake503Error(APIError):
        def __init__(self) -> None:
            Exception.__init__(self, "503 Service Unavailable")
            self.code = 503

    settings = Settings(gemini_api_key="fake-failover-key", gemini_model="gemini-3.6-flash")
    mock_sdk_client = MagicMock()
    expected_response = GeminiConversationAnalysisResponse(
        speaker_attributions=[],
        conversation_intelligence=ConversationIntelligenceData(),
        checklist_assessments=[],
    )

    def _side_effect(*, model: str, contents, config):
        if model == "gemini-3.6-flash":
            raise Fake503Error()
        assert model == "gemini-3.5-flash"
        return SimpleNamespace(
            parsed=expected_response,
            text=expected_response.model_dump_json(),
        )

    mock_sdk_client.models.generate_content.side_effect = _side_effect
    mock_sdk_client.models.list.return_value = [
        SimpleNamespace(name="models/gemini-3.6-flash", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/gemini-3.5-flash", supported_actions=["generateContent"]),
    ]
    monkeypatch.setattr("app.services.gemini_client.genai.Client", lambda api_key: mock_sdk_client)
    monkeypatch.setattr("app.services.gemini_client.time.sleep", lambda _: None)

    wrapper = GeminiClientWrapper(settings=settings)
    parsed, meta = wrapper.generate_structured_with_meta(
        contents="test prompt",
        response_schema=GeminiConversationAnalysisResponse,
    )
    assert isinstance(parsed, GeminiConversationAnalysisResponse)
    assert meta["model_name"] == "gemini-3.5-flash"


def test_select_diverse_candidates_spans_tiers() -> None:
    from app.services.gemini_client import _select_diverse_candidates

    ranked = [
        "gemini-3.8-flash",
        "gemini-3.6-flash",
        "gemini-3.5-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.6-pro",
    ]
    selected = _select_diverse_candidates(ranked, exclude_model="gemini-3.8-flash", limit=4)
    assert "gemini-3.6-flash" in selected
    assert "gemini-3.5-flash-lite" in selected
    assert "gemini-3.6-pro" in selected


def test_gemini_falls_back_to_plain_json_mode_when_schema_mode_503s(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from google.genai.errors import APIError

    class Fake503Error(APIError):
        def __init__(self) -> None:
            Exception.__init__(self, "503 Service Unavailable")
            self.code = 503

    settings = Settings(gemini_api_key="fake-json-fallback-key", gemini_model="gemini-3.8-flash")
    mock_sdk_client = MagicMock()
    expected_response = GeminiConversationAnalysisResponse(
        speaker_attributions=[],
        conversation_intelligence=ConversationIntelligenceData(),
        checklist_assessments=[],
    )

    def _side_effect(*, model: str, contents, config):
        if "response_schema" in config:
            raise Fake503Error()
        assert config["response_mime_type"] == "application/json"
        return SimpleNamespace(
            parsed=None,
            text=expected_response.model_dump_json(),
        )

    mock_sdk_client.models.generate_content.side_effect = _side_effect
    mock_sdk_client.models.list.return_value = [
        SimpleNamespace(name="models/gemini-3.8-flash", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/gemini-3.5-flash-lite", supported_actions=["generateContent"]),
    ]
    monkeypatch.setattr("app.services.gemini_client.genai.Client", lambda api_key: mock_sdk_client)
    monkeypatch.setattr("app.services.gemini_client.time.sleep", lambda _: None)

    wrapper = GeminiClientWrapper(settings=settings)
    parsed = wrapper.generate_structured(
        contents="test prompt",
        response_schema=GeminiConversationAnalysisResponse,
    )
    assert isinstance(parsed, GeminiConversationAnalysisResponse)


def test_groq_llm_direct_and_auto_failover_on_gemini_503(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from google.genai.errors import APIError

    class Fake503Error(APIError):
        def __init__(self) -> None:
            Exception.__init__(self, "503 Service Unavailable")
            self.code = 503

    expected_response = GeminiConversationAnalysisResponse(
        speaker_attributions=[],
        conversation_intelligence=ConversationIntelligenceData(),
        checklist_assessments=[],
    )

    mock_gemini_client = MagicMock()
    mock_gemini_client.models.generate_content.side_effect = Fake503Error()
    mock_gemini_client.models.list.return_value = []

    mock_groq_client = MagicMock()
    mock_groq_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=expected_response.model_dump_json())
            )
        ],
        usage=SimpleNamespace(prompt_tokens=200, completion_tokens=80, total_tokens=280),
    )

    monkeypatch.setattr("app.services.gemini_client.genai.Client", lambda api_key: mock_gemini_client)
    monkeypatch.setattr("app.services.gemini_client.Groq", lambda api_key: mock_groq_client)
    monkeypatch.setattr("app.services.gemini_client.time.sleep", lambda _: None)

    # 1. Auto mode fails over from Gemini 503 to Groq
    auto_settings = Settings(
        llm_provider="auto",
        gemini_api_key="fake-gemini-key",
        gemini_model="gemini-3.8-flash",
        groq_api_key="gsk_fake_groq_key",
        groq_llm_model="llama-3.3-70b-versatile",
    )
    auto_wrapper = GeminiClientWrapper(settings=auto_settings)
    parsed, meta = auto_wrapper.generate_structured_with_meta(
        contents="test prompt",
        response_schema=GeminiConversationAnalysisResponse,
    )
    assert isinstance(parsed, GeminiConversationAnalysisResponse)
    assert meta["model_name"] == "groq:llama-3.3-70b-versatile"
    assert meta["total_tokens"] == 280

    # 2. Explicit llm_provider="groq" calls Groq directly without touching Gemini
    mock_gemini_client.reset_mock()
    groq_settings = Settings(
        llm_provider="groq",
        groq_api_key="gsk_fake_groq_key",
        groq_llm_model="llama-3.3-70b-versatile",
    )
    groq_wrapper = GeminiClientWrapper(settings=groq_settings)
    parsed2, meta2 = groq_wrapper.generate_structured_with_meta(
        contents="test prompt",
        response_schema=GeminiConversationAnalysisResponse,
    )
    assert isinstance(parsed2, GeminiConversationAnalysisResponse)
    assert meta2["model_name"] == "groq:llama-3.3-70b-versatile"
    mock_gemini_client.models.generate_content.assert_not_called()


def test_compact_json_schema_and_markdown_extraction() -> None:
    from app.services.gemini_client import _compact_json_schema, _extract_json_payload

    full_schema = GeminiConversationAnalysisResponse.model_json_schema()
    compact_schema = _compact_json_schema(full_schema)
    assert "title" not in compact_schema
    assert len(str(compact_schema)) < len(str(full_schema))

    fenced = 'Here is the JSON:\n```json\n{"speaker_attributions": []}\n```'
    assert _extract_json_payload(fenced) == '{"speaker_attributions": []}'


def test_groq_normalizes_nested_checklist_and_retries_missing_field(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    # 1. Nested checklist_assessments inside conversation_intelligence is lifted automatically
    nested_payload = json.dumps(
        {
            "speaker_attributions": [],
            "conversation_intelligence": {
                "questions_asked": None,
                "checklist_assessments": [
                    {
                        "activity_id": "stock_availability",
                        "status": "MISSED",
                        "evidence": None,
                        "rationale": "Not discussed.",
                    }
                ],
            },
        }
    )
    validated = GeminiClientWrapper._validate_groq_json(
        nested_payload,
        GeminiConversationAnalysisResponse,
    )
    assert len(validated.checklist_assessments) == 1
    assert validated.conversation_intelligence.questions_asked == []

    # 2. Missing top-level checklist_assessments triggers 1 corrective retry and succeeds
    incomplete_json = json.dumps(
        {
            "speaker_attributions": [],
            "conversation_intelligence": {"questions_asked": []},
        }
    )
    complete_json = GeminiConversationAnalysisResponse(
        speaker_attributions=[],
        conversation_intelligence=ConversationIntelligenceData(),
        checklist_assessments=[
            GeminiChecklistAssessment(
                activity_id="business_performance",
                status=ChecklistStatus.MISSED,
                evidence=None,
                rationale="Not discussed.",
            )
        ],
    ).model_dump_json()

    mock_groq_client = MagicMock()
    mock_groq_client.models.list.return_value = SimpleNamespace(
        data=[SimpleNamespace(id="llama-3.3-70b-versatile")]
    )
    mock_groq_client.chat.completions.create.side_effect = [
        SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=incomplete_json))],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50, total_tokens=150),
        ),
        SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=complete_json))],
            usage=SimpleNamespace(prompt_tokens=120, completion_tokens=60, total_tokens=180),
        ),
    ]
    monkeypatch.setattr("app.services.gemini_client.Groq", lambda api_key: mock_groq_client)

    wrapper = GeminiClientWrapper(
        settings=Settings(
            llm_provider="groq",
            groq_api_key="gsk_test",
            groq_llm_model="llama-3.3-70b-versatile",
        )
    )
    parsed, meta = wrapper.generate_structured_with_meta(
        contents="test",
        response_schema=GeminiConversationAnalysisResponse,
    )
    assert len(parsed.checklist_assessments) == 1
    assert meta["total_tokens"] == 330
    assert mock_groq_client.chat.completions.create.call_count == 2


def test_single_groq_call_handles_analysis_and_coaching(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.services.coaching_service import CoachingService

    combined_payload = CombinedVisitAnalysisResponse(
        speaker_attributions=[
            SegmentSpeakerAttribution(segment_index=0, speaker=SpeakerRole.REPRESENTATIVE)
        ],
        conversation_intelligence=ConversationIntelligenceData(),
        checklist_assessments=[
            GeminiChecklistAssessment(
                activity_id="stock_availability",
                status=ChecklistStatus.COVERED_AND_ANSWERED,
                evidence="[00:02] Checking stock now.",
                rationale="Stock checked.",
            )
        ],
        draft_coaching=GeminiCoachingResponse(
            coaching_summary="Checked stock well; missed remaining discovery.",
            strengths=[
                CoachingStrength(
                    activity_id="stock_availability",
                    behavior="Checked shelf stock directly.",
                    evidence="[00:02] Checking stock now.",
                    impact="Surfaced replenishment needs.",
                )
            ],
            recommendations=[
                GeminiCoachingRecommendation(
                    priority=CoachingPriority.HIGH,
                    activity_id="competitor_activity",
                    identified_gap="Missed competitor check.",
                    evidence="No competitor discussion.",
                    recommended_action="Ask about competing brands.",
                    reason="Protects shelf share.",
                    suggested_question="Which competing brands are moving well?",
                )
            ],
        ),
    ).model_dump_json()

    mock_groq_client = MagicMock()
    mock_groq_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=combined_payload))],
        usage=SimpleNamespace(prompt_tokens=300, completion_tokens=150, total_tokens=450),
    )
    monkeypatch.setattr("app.services.gemini_client.Groq", lambda api_key: mock_groq_client)

    wrapper = GeminiClientWrapper(
        settings=Settings(
            llm_provider="groq",
            groq_api_key="gsk_single_call",
            groq_llm_model="llama-3.3-70b-versatile",
        )
    )
    ai_svc = AIAnalysisService(gemini_client=wrapper)
    checklist_svc = ChecklistService()
    coaching_svc = CoachingService(gemini_client=wrapper)

    transcript = TranscriptData(
        primary_language="English",
        speaker_identification_feasible=False,
        timestamps_preserved=True,
        segments=[
            TranscriptSegment(
                speaker=SpeakerRole.UNKNOWN,
                start_timestamp="00:02",
                end_timestamp="00:05",
                text="Checking stock now.",
            )
        ],
        full_transcript="[00:02] Checking stock now.",
    )

    analysis, usage = ai_svc.analyze_conversation_with_usage(
        transcript=transcript,
        checklist_activities=checklist_svc.activities,
        include_coaching=True,
    )
    checklist = checklist_svc.evaluate(analysis.checklist_assessments, visit_id="v-single")
    coaching = coaching_svc.finalize_from_draft(
        draft_coaching=analysis.draft_coaching,  # type: ignore[arg-type]
        transcript=transcript,
        intelligence=analysis.conversation_intelligence,
        checklist=checklist,
        visit_id="v-single",
    )

    # Exactly 1 Groq chat completion call and 0 GET /models calls
    assert mock_groq_client.models.list.call_count == 0
    assert mock_groq_client.chat.completions.create.call_count == 1
    assert usage["total_tokens"] == 450
    assert len(coaching.strengths) == 1
    assert coaching.total_recommendations >= 1


def test_groq_404_discovers_and_caches_active_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx
    from groq import APIStatusError

    ok_json = GeminiConversationAnalysisResponse(
        speaker_attributions=[],
        conversation_intelligence=ConversationIntelligenceData(),
        checklist_assessments=[],
    ).model_dump_json()

    def _side_effect(*, model: str, **kwargs):
        if model == "retired-groq-model":
            req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
            resp = httpx.Response(404, request=req)
            raise APIStatusError("model_not_found", response=resp, body=None)
        assert model == "openai/gpt-oss-120b"
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=ok_json))],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50, total_tokens=150),
        )

    mock_groq_client = MagicMock()
    mock_groq_client.chat.completions.create.side_effect = _side_effect
    mock_groq_client.models.list.return_value = SimpleNamespace(
        data=[
            SimpleNamespace(id="whisper-large-v3-turbo"),
            SimpleNamespace(id="openai/gpt-oss-120b"),
        ]
    )
    monkeypatch.setattr("app.services.gemini_client.Groq", lambda api_key: mock_groq_client)

    wrapper = GeminiClientWrapper(
        settings=Settings(
            llm_provider="groq",
            groq_api_key="gsk_404_cache_test",
            groq_llm_model="retired-groq-model",
        )
    )
    _, meta1 = wrapper.generate_structured_with_meta(
        contents="first",
        response_schema=GeminiConversationAnalysisResponse,
    )
    assert meta1["model_name"] == "groq:openai/gpt-oss-120b"
    assert mock_groq_client.models.list.call_count == 1

    # Second call uses cached active model directly with 0 extra models.list() or 404 calls
    _, meta2 = wrapper.generate_structured_with_meta(
        contents="second",
        response_schema=GeminiConversationAnalysisResponse,
    )
    assert meta2["model_name"] == "groq:openai/gpt-oss-120b"
    assert mock_groq_client.models.list.call_count == 1


def test_speech_recognition_parallel_chunks_preserve_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeParallelRecognizer:
        def __init__(self) -> None:
            self.operation_timeout = None

        def recognize_google(self, audio_data, language: str = "en-IN", show_all: bool = True):
            # Distinguish chunk by first frame byte value
            tag = audio_data.frame_data[0]
            return {"alternative": [{"transcript": f"chunk-{tag}", "confidence": 0.9}]}

    def _fake_record(self, source, duration=None):
        idx = getattr(source, "_idx", 0)
        source._idx = idx + 1
        return sr.AudioData(bytes([idx + 1, 0]) * 400, 8000, 2)

    monkeypatch.setattr(sr.Recognizer, "record", _fake_record)
    monkeypatch.setattr("app.services.transcription_service.sr.Recognizer", FakeParallelRecognizer)

    settings = Settings(
        stt_provider="speech_recognition",
        stt_language="en-IN",
        stt_chunk_seconds=5,
    )
    service = TranscriptionService(settings=settings)
    wav_bytes = make_valid_wav_bytes(duration_ms=11_000)  # 3 chunks: 0-5, 5-10, 10-11
    audio = ValidatedAudio(
        filename="parallel.wav",
        audio_format="wav",
        mime_type="audio/wav",
        size_bytes=len(wav_bytes),
        content=wav_bytes,
    )

    result = service.transcribe(audio)
    assert [seg.text for seg in result.segments] == ["chunk-1", "chunk-2", "chunk-3"]
    assert [seg.start_timestamp for seg in result.segments] == ["00:00", "00:05", "00:10"]


def test_groq_whisper_large_v3_stt_and_provider_switch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_groq_client = MagicMock()
    mock_groq_client.audio.transcriptions.create.return_value = SimpleNamespace(
        text="Send two boxes of 30g tomorrow morning.",
        language="english",
        duration=14.2,
        segments=[
            {
                "start": 0.5,
                "end": 5.2,
                "text": " Send two boxes of 30g tomorrow morning. ",
                "avg_logprob": -0.18,
                "no_speech_prob": 0.01,
            }
        ],
    )
    monkeypatch.setattr("app.services.transcription_service.Groq", lambda api_key: mock_groq_client)

    settings = Settings(
        stt_provider="groq",
        groq_api_key="gsk_stt_test",
        groq_stt_model="whisper-large-v3",
    )
    service = TranscriptionService(settings=settings)
    wav_bytes = make_valid_wav_bytes(duration_ms=2000)
    audio = ValidatedAudio(
        filename="mock_call_02.wav",
        audio_format="wav",
        mime_type="audio/wav",
        size_bytes=len(wav_bytes),
        content=wav_bytes,
    )

    result = service.transcribe(audio)
    call_kwargs = mock_groq_client.audio.transcriptions.create.call_args.kwargs
    assert call_kwargs["model"] == "whisper-large-v3"
    assert call_kwargs["response_format"] == "verbose_json"
    assert result.stt_engine_used == "groq:whisper-large-v3"
    assert result.audio_duration_seconds == 14.2
    assert result.primary_language == "English"
    assert result.segments[0].text == "Send two boxes of 30g tomorrow morning."
    assert result.segments[0].is_uncertain is False

    # Missing GROQ_API_KEY raises ConfigurationError when STT_PROVIDER=groq
    no_key_svc = TranscriptionService(
        settings=Settings(stt_provider="groq", groq_api_key="")
    )
    with pytest.raises(ConfigurationError) as exc_info:
        no_key_svc.transcribe(audio)
    assert exc_info.value.error_code == "GROQ_NOT_CONFIGURED"


@pytest.mark.skipif(
    not os.getenv("GEMINI_API_KEY")
    or os.getenv("GEMINI_API_KEY") == "your_gemini_api_key_here"
    or os.getenv("RUN_LIVE_GEMINI_TESTS", "").lower() != "true",
    reason="Set GEMINI_API_KEY and RUN_LIVE_GEMINI_TESTS=true to run live Gemini API test.",
)
def test_live_gemini_transcript_analysis_smoke() -> None:
    service = AIAnalysisService()
    sample_transcript = TranscriptData(
        primary_language="English",
        secondary_languages=[],
        speaker_identification_feasible=False,
        timestamps_preserved=True,
        segments=[
            TranscriptSegment(
                speaker=SpeakerRole.UNKNOWN,
                start_timestamp="00:01",
                end_timestamp="00:05",
                text="Good morning, how is your cough syrup stock doing?",
            ),
            TranscriptSegment(
                speaker=SpeakerRole.UNKNOWN,
                start_timestamp="00:06",
                end_timestamp="00:11",
                text="Running low, send 20 bottles tomorrow.",
            ),
        ],
        full_transcript="[00:01] Good morning, how is your cough syrup stock doing?\n[00:06] Running low, send 20 bottles tomorrow.",
    )
    analysis = service.analyze_conversation(sample_transcript, ChecklistService().activities)
    assert len(analysis.checklist_assessments) == 10
