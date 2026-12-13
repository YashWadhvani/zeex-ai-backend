"""Tests for local Whisper STT and google-genai Gemini analysis integration."""

import os
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app.core.config import Settings
from app.core.exceptions import ConfigurationError
from app.models.schemas import (
    ChecklistStatus,
    ConversationIntelligenceData,
    GeminiChecklistAssessment,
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


def test_whisper_transcribes_audio_with_timestamps_and_cleans_up_temp_file() -> None:
    captured_paths: list[str] = []

    class FakeWhisperModel:
        def transcribe(self, path: str, beam_size: int = 5, vad_filter: bool = True):
            captured_paths.append(path)
            assert os.path.exists(path)
            segments = [
                SimpleNamespace(start=1.2, end=4.8, text=" Hello, how are syrup sales moving? "),
                SimpleNamespace(start=5.1, end=9.6, text=" Very well, need 10 more packs. "),
            ]
            info = SimpleNamespace(language="en", language_probability=0.97)
            return iter(segments), info

    settings = Settings(whisper_model_size="base", whisper_device="cpu", whisper_compute_type="int8")
    service = TranscriptionService(settings=settings, whisper_model=FakeWhisperModel())

    wav_bytes = make_valid_wav_bytes()
    audio = ValidatedAudio(
        filename="visit_sample.wav",
        audio_format="wav",
        mime_type="audio/wav",
        size_bytes=len(wav_bytes),
        content=wav_bytes,
    )

    result = service.transcribe(audio)
    assert len(captured_paths) == 1
    # Temp audio file must be removed immediately after Whisper finishes
    assert not os.path.exists(captured_paths[0])

    assert result.primary_language == "English"
    assert result.timestamps_preserved is True
    assert result.speaker_identification_feasible is False
    assert len(result.segments) == 2
    assert result.segments[0].start_timestamp == "00:01"
    assert result.segments[0].end_timestamp == "00:05"
    assert result.segments[0].speaker == SpeakerRole.UNKNOWN
    assert result.segments[0].text == "Hello, how are syrup sales moving?"


def test_whisper_handles_silence_without_fabricating_speech() -> None:
    class SilentWhisperModel:
        def transcribe(self, path: str, beam_size: int = 5, vad_filter: bool = True):
            return iter([]), SimpleNamespace(language="en", language_probability=0.4)

    service = TranscriptionService(whisper_model=SilentWhisperModel())
    wav_bytes = make_valid_wav_bytes()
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


def test_whisper_flags_uncertain_segments_and_requests_human_review_without_altering_text() -> None:
    class UncertainWhisperModel:
        def transcribe(
            self,
            path: str,
            beam_size: int = 5,
            vad_filter: bool = True,
            word_timestamps: bool = True,
            condition_on_previous_text: bool = False,
        ):
            segments = [
                SimpleNamespace(
                    start=22.0,
                    end=27.0,
                    text="I think Parasip 650, I have been 18 steps left.",
                    avg_logprob=-1.05,
                    no_speech_prob=0.1,
                    words=[
                        SimpleNamespace(word="18", probability=0.88),
                        SimpleNamespace(word="steps", probability=0.31),
                        SimpleNamespace(word="left.", probability=0.85),
                    ],
                ),
                SimpleNamespace(
                    start=48.0,
                    end=52.0,
                    text="Then better send me 10 more for off-cuter ml.",
                    avg_logprob=-0.95,
                    no_speech_prob=0.1,
                    words=[
                        SimpleNamespace(word="10", probability=0.90),
                        SimpleNamespace(word="off-cuter", probability=0.22),
                    ],
                ),
            ]
            info = SimpleNamespace(language="en", language_probability=0.42, duration=83.09)
            return iter(segments), info

    service = TranscriptionService(whisper_model=UncertainWhisperModel())
    wav_bytes = make_valid_wav_bytes()
    audio = ValidatedAudio(
        filename="uncertain.wav",
        audio_format="wav",
        mime_type="audio/wav",
        size_bytes=len(wav_bytes),
        content=wav_bytes,
    )

    result = service.transcribe(audio)
    # Original transcript text must NEVER be silently rewritten
    assert result.segments[0].text == "I think Parasip 650, I have been 18 steps left."
    assert result.segments[1].text == "Then better send me 10 more for off-cuter ml."
    assert result.segments[0].is_uncertain is True
    assert result.segments[1].is_uncertain is True
    assert "steps" in (result.segments[0].uncertainty_reason or "")
    assert "off-cuter" in (result.segments[1].uncertainty_reason or "")
    assert result.language_confidence == 0.42
    assert result.audio_duration_seconds == 83.09
    assert result.needs_human_review is True
    assert len(result.review_reasons) >= 1


def test_whisper_retries_without_vad_when_vad_fails() -> None:
    calls: list[bool] = []

    class VadFailingWhisperModel:
        def transcribe(
            self,
            path: str,
            beam_size: int = 5,
            vad_filter: bool = True,
            word_timestamps: bool = True,
            condition_on_previous_text: bool = False,
        ):
            calls.append(vad_filter)
            if vad_filter:
                raise RuntimeError("onnxruntime pthread_setaffinity_np failed")
            return (
                iter([SimpleNamespace(start=0.0, end=2.0, text="Hello store.")]),
                SimpleNamespace(language="en", language_probability=0.95, duration=2.0),
            )

    settings = Settings(whisper_vad_filter=True)
    service = TranscriptionService(settings=settings, whisper_model=VadFailingWhisperModel())
    wav_bytes = make_valid_wav_bytes()
    audio = ValidatedAudio(
        filename="render_vad.wav",
        audio_format="wav",
        mime_type="audio/wav",
        size_bytes=len(wav_bytes),
        content=wav_bytes,
    )

    result = service.transcribe(audio)
    assert calls == [True, False]
    assert result.segments[0].text == "Hello store."


def test_ai_analysis_receives_whisper_transcript_and_applies_speaker_labels(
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

    whisper_transcript = TranscriptData(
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
    analysis = service.analyze_conversation(whisper_transcript, checklist_activities)

    # All 10 checklist activities are normalized even if Gemini omits some
    assert len(analysis.checklist_assessments) == 10
    mock_sdk_client.models.generate_content.assert_called_once()

    enriched = service.apply_speaker_attributions(whisper_transcript, analysis.speaker_attributions)
    assert enriched.speaker_identification_feasible is True
    assert enriched.segments[0].speaker == SpeakerRole.REPRESENTATIVE
    assert enriched.segments[1].speaker == SpeakerRole.RETAILER
    # Whisper verbatim text and timestamps remain untouched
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
