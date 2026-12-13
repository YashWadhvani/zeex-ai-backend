"""Speech-to-text service supporting local faster-whisper (default) and optional Gemini STT."""

import gc
import io
import logging
import math
import os
import tempfile
import threading
import wave
from typing import Any, Dict, List, Optional, Tuple

# Guard ONNX Runtime / OpenMP against thread-affinity crashes in cloud containers (e.g. Render)
os.environ.setdefault("ORT_DISABLE_CPU_AFFINITY", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from google.genai import types

from app.core.config import Settings, get_settings
from app.core.exceptions import AIServiceError, AudioValidationError
from app.models.schemas import (
    GeminiTranscriptResponse,
    SpeakerRole,
    TranscriptData,
    TranscriptSegment,
)
from app.services.audio_service import ValidatedAudio
from app.services.gemini_client import GeminiClientWrapper

logger = logging.getLogger(__name__)

LANGUAGE_NAMES: Dict[str, str] = {
    "en": "English",
    "hi": "Hindi",
    "ta": "Tamil",
    "te": "Telugu",
    "mr": "Marathi",
    "bn": "Bengali",
    "gu": "Gujarati",
    "kn": "Kannada",
    "ml": "Malayalam",
    "pa": "Punjabi",
    "ur": "Urdu",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "ar": "Arabic",
}

GEMINI_STT_SYSTEM_PROMPT = """You are a forensic audio transcription engine for field-sales calls.
1. Transcribe ONLY clearly audible words. NEVER invent or silently alter unclear words.
2. Mark unintelligible speech as [inaudible] and set is_uncertain=true on that segment with uncertainty_reason.
3. Keep product names and numeric quantities strictly traceable to what is heard; if phonetically unclear, preserve best literal transcription and set is_uncertain=true.
4. Assign 'representative', 'retailer', or 'unknown' only when conversational evidence supports it.
5. Preserve MM:SS timestamps when observable; otherwise set timestamps to null.
6. Set needs_human_review=true if any segments are uncertain or audio clarity is low."""

_model_lock = threading.Lock()
_model_cache: Dict[Tuple[str, str, str], object] = {}


def _format_mm_ss(seconds: Optional[float]) -> Optional[str]:
    if seconds is None or seconds < 0:
        return None
    total_seconds = int(round(seconds))
    minutes, secs = divmod(total_seconds, 60)
    return f"{minutes:02d}:{secs:02d}"


def _resolve_language_name(code: Optional[str]) -> str:
    if not code:
        return "Unknown"
    cleaned = code.strip().lower()
    return LANGUAGE_NAMES.get(cleaned, cleaned.upper())


def _measure_wav_duration_seconds(audio: ValidatedAudio) -> Optional[float]:
    if audio.audio_format != "wav":
        return None
    try:
        with wave.open(io.BytesIO(audio.content), "rb") as wf:
            rate = wf.getframerate()
            if rate > 0:
                return round(wf.getnframes() / float(rate), 2)
    except Exception:
        return None
    return None


class TranscriptionService:
    """Transcribes WAV/M4A audio via local faster-whisper (default) or Gemini STT when configured."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        whisper_model: Optional[object] = None,
        gemini_client: Optional[GeminiClientWrapper] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._injected_model = whisper_model
        self._gemini_client = gemini_client
        self.last_usage_meta: Dict[str, Any] = {}

    def _get_whisper_model(self):
        if self._injected_model is not None:
            return self._injected_model

        key = (
            self.settings.whisper_model_size,
            self.settings.whisper_device,
            self.settings.whisper_compute_type,
        )
        with _model_lock:
            if key not in _model_cache:
                try:
                    from faster_whisper import WhisperModel
                except ImportError as exc:
                    raise AIServiceError(
                        "faster-whisper is not installed. Run 'pip install -r requirements.txt'.",
                        status_code=503,
                        error_code="WHISPER_NOT_INSTALLED",
                    ) from exc

                logger.info(
                    "Loading local WhisperModel(size=%s, device=%s, compute_type=%s, cpu_threads=%s)",
                    key[0],
                    key[1],
                    key[2],
                    self.settings.whisper_cpu_threads,
                )
                model_kwargs: Dict[str, Any] = {
                    "device": key[1],
                    "compute_type": key[2],
                    "cpu_threads": self.settings.whisper_cpu_threads,
                    "num_workers": 1,
                }
                if not os.access(os.path.expanduser("~"), os.W_OK):
                    cache_dir = os.path.join(tempfile.gettempdir(), "zeex_whisper_cache")
                    os.makedirs(cache_dir, exist_ok=True)
                    model_kwargs["download_root"] = cache_dir

                _model_cache[key] = WhisperModel(key[0], **model_kwargs)
            return _model_cache[key]

    @property
    def active_stt_model_label(self) -> str:
        if self.settings.stt_provider == "gemini" and self._injected_model is None:
            return f"gemini:{self.settings.gemini_model}"
        return f"faster-whisper:{self.settings.whisper_model_size}"

    def transcribe(self, audio: ValidatedAudio) -> TranscriptData:
        """Transcribe validated audio without storing recordings permanently."""
        if self.settings.stt_provider == "gemini" and self._injected_model is None:
            return self._transcribe_with_gemini(audio)
        return self._transcribe_with_whisper(audio)

    def _run_whisper_transcribe(self, model: Any, temp_path: str, *, vad_filter: bool):
        try:
            raw_segments, info = model.transcribe(
                temp_path,
                beam_size=5,
                vad_filter=vad_filter,
                word_timestamps=True,
                condition_on_previous_text=False,
            )
        except TypeError:
            # Backward compatibility with simple mocked WhisperModel.transcribe signatures
            raw_segments, info = model.transcribe(
                temp_path,
                beam_size=5,
                vad_filter=vad_filter,
            )
        # Materialize lazy generator inside retry scope so VAD/decoder errors are caught here
        return list(raw_segments), info

    def _transcribe_with_whisper(self, audio: ValidatedAudio) -> TranscriptData:
        suffix = f".{audio.audio_format}"
        temp_path: Optional[str] = None

        try:
            model = self._get_whisper_model()
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(audio.content)
                temp_path = tmp.name

            try:
                raw_segments, info = self._run_whisper_transcribe(
                    model,
                    temp_path,
                    vad_filter=self.settings.whisper_vad_filter,
                )
            except Exception as vad_exc:
                if self.settings.whisper_vad_filter and not self._is_decode_error(vad_exc):
                    logger.warning(
                        "Whisper transcription failed with vad_filter=True (%s); retrying with vad_filter=False.",
                        type(vad_exc).__name__,
                    )
                    raw_segments, info = self._run_whisper_transcribe(
                        model,
                        temp_path,
                        vad_filter=False,
                    )
                else:
                    raise

            segments: List[TranscriptSegment] = []
            lines: List[str] = []

            for seg in raw_segments:
                text = (getattr(seg, "text", "") or "").strip()
                if not text:
                    continue
                start_ts = _format_mm_ss(getattr(seg, "start", None))
                end_ts = _format_mm_ss(getattr(seg, "end", None))

                confidence_score, is_uncertain, uncertainty_reason = (
                    self._evaluate_whisper_segment_uncertainty(seg, text)
                )

                segments.append(
                    TranscriptSegment(
                        speaker=SpeakerRole.UNKNOWN,
                        speaker_confidence_note=None,
                        start_timestamp=start_ts,
                        end_timestamp=end_ts,
                        text=text,
                        is_uncertain=is_uncertain,
                        confidence_score=confidence_score,
                        uncertainty_reason=uncertainty_reason,
                    )
                )
                ts_prefix = f"[{start_ts}] " if start_ts else ""
                lines.append(f"{ts_prefix}{text}")

        except (AudioValidationError, AIServiceError):
            raise
        except Exception as exc:
            if self._is_decode_error(exc):
                raise AudioValidationError(
                    "Audio file could not be decoded by Whisper STT. Please check the recording is not corrupted.",
                    status_code=400,
                    error_code="AUDIO_DECODE_ERROR",
                ) from exc
            logger.exception("Local Whisper transcription failed")
            if self.settings.stt_fallback_to_gemini and self.settings.is_gemini_configured:
                logger.warning("Falling back to Gemini STT after Whisper failure.")
                return self._transcribe_with_gemini(audio)
            raise AIServiceError(
                "Local Whisper speech-to-text processing failed.",
                status_code=500,
                error_code="WHISPER_TRANSCRIPTION_ERROR",
                details={
                    "error_type": type(exc).__name__,
                    "hint": (
                        "On memory/CPU-constrained hosts like Render Free Tier, set STT_PROVIDER=gemini "
                        "(or WHISPER_MODEL_SIZE=tiny and WHISPER_VAD_FILTER=false)."
                    ),
                },
            ) from exc
        finally:
            if temp_path and os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except OSError:
                    logger.warning("Failed to remove temporary audio file after transcription.")
            gc.collect()

        detected_lang = _resolve_language_name(getattr(info, "language", None))
        raw_lang_prob = getattr(info, "language_probability", None)
        lang_confidence = (
            round(float(raw_lang_prob), 4)
            if isinstance(raw_lang_prob, (int, float))
            else None
        )
        raw_duration = getattr(info, "duration", None)
        audio_duration = (
            round(float(raw_duration), 2)
            if isinstance(raw_duration, (int, float)) and raw_duration >= 0
            else _measure_wav_duration_seconds(audio)
        )

        review_reasons = self._build_review_reasons(
            segments=segments,
            language_confidence=lang_confidence,
        )
        needs_human_review = len(review_reasons) > 0

        prob_note = (
            f" (language confidence {lang_confidence:.0%})"
            if lang_confidence is not None
            else ""
        )
        review_note = (
            " Human review requested due to low confidence or uncertain segments."
            if needs_human_review
            else ""
        )

        if not segments:
            return TranscriptData(
                primary_language=detected_lang,
                secondary_languages=[],
                speaker_identification_feasible=False,
                timestamps_preserved=False,
                segments=[],
                full_transcript="[no intelligible speech detected]",
                transcription_notes=(
                    f"Transcribed locally via faster-whisper ({self.settings.whisper_model_size}){prob_note}. "
                    "No intelligible speech segments were detected."
                ),
                audio_duration_seconds=audio_duration,
                language_confidence=lang_confidence,
                needs_human_review=True,
                review_reasons=review_reasons or ["No intelligible speech segments detected."],
                stt_engine_used=f"faster-whisper:{self.settings.whisper_model_size}",
                audio_filename=audio.filename,
                audio_format=audio.audio_format,
            )

        return TranscriptData(
            primary_language=detected_lang,
            secondary_languages=[],
            speaker_identification_feasible=False,
            timestamps_preserved=any(s.start_timestamp is not None for s in segments),
            segments=segments,
            full_transcript="\n".join(lines),
            transcription_notes=(
                f"Transcribed locally via faster-whisper ({self.settings.whisper_model_size}){prob_note}.{review_note}"
            ),
            audio_duration_seconds=audio_duration,
            language_confidence=lang_confidence,
            needs_human_review=needs_human_review,
            review_reasons=review_reasons,
            stt_engine_used=f"faster-whisper:{self.settings.whisper_model_size}",
            audio_filename=audio.filename,
            audio_format=audio.audio_format,
        )

    @staticmethod
    def _is_decode_error(exc: Exception) -> bool:
        msg = str(exc).lower()
        return any(tok in msg for tok in ("invalid data", "could not open", "decode"))

    @staticmethod
    def _evaluate_whisper_segment_uncertainty(
        seg: object,
        text: str,
    ) -> Tuple[Optional[float], bool, Optional[str]]:
        """Derive segment confidence & uncertainty flags from Whisper acoustic signals."""
        reasons: List[str] = []
        confidence_score: Optional[float] = None

        words = getattr(seg, "words", None)
        low_conf_words: List[str] = []
        word_probs: List[float] = []
        if isinstance(words, list) and words:
            for w in words:
                prob = getattr(w, "probability", None)
                if isinstance(prob, (int, float)):
                    word_probs.append(float(prob))
                    if prob < 0.45:
                        token = (getattr(w, "word", "") or "").strip()
                        if token:
                            low_conf_words.append(f"'{token}' ({prob:.2f})")

        avg_logprob = getattr(seg, "avg_logprob", None)
        no_speech_prob = getattr(seg, "no_speech_prob", None)

        if word_probs:
            confidence_score = round(sum(word_probs) / len(word_probs), 4)
        elif isinstance(avg_logprob, (int, float)):
            confidence_score = round(max(0.0, min(1.0, math.exp(float(avg_logprob)))), 4)

        if "[inaudible]" in text.lower():
            reasons.append("Contains unintelligible speech marker [inaudible].")
        if low_conf_words:
            sample = ", ".join(low_conf_words[:3])
            reasons.append(f"Low word-level acoustic probability for {sample}.")
        if isinstance(avg_logprob, (int, float)) and avg_logprob < -0.75:
            reasons.append(f"Low segment acoustic log-probability ({avg_logprob:.2f}).")
        elif confidence_score is not None and confidence_score < 0.65:
            reasons.append(f"Low segment confidence ({confidence_score:.2f}).")
        if isinstance(no_speech_prob, (int, float)) and no_speech_prob > 0.6:
            reasons.append(f"Elevated non-speech probability ({no_speech_prob:.2f}).")

        is_uncertain = len(reasons) > 0
        return (
            confidence_score,
            is_uncertain,
            " ".join(reasons) if reasons else None,
        )

    @staticmethod
    def _build_review_reasons(
        *,
        segments: List[TranscriptSegment],
        language_confidence: Optional[float],
    ) -> List[str]:
        reasons: List[str] = []
        if language_confidence is not None and language_confidence < 0.60:
            reasons.append(
                f"Language detection confidence is low ({language_confidence:.0%}); accented or mixed-language speech may reduce transcription accuracy."
            )
        if not segments:
            reasons.append("No intelligible speech detected in recording.")
            return reasons

        uncertain_count = sum(1 for seg in segments if seg.is_uncertain)
        if uncertain_count > 0:
            ratio = uncertain_count / len(segments)
            if ratio >= 0.20 or uncertain_count >= 2:
                reasons.append(
                    f"{uncertain_count} of {len(segments)} transcript segments flagged as uncertain; verify product names and numeric quantities."
                )
        return reasons

    def _transcribe_with_gemini(self, audio: ValidatedAudio) -> TranscriptData:
        """Optional Gemini native audio STT mode for benchmarking accuracy and latency."""
        gemini = self._gemini_client or GeminiClientWrapper(self.settings)
        audio_duration = _measure_wav_duration_seconds(audio)

        if audio.size_bytes <= self.settings.inline_audio_limit_bytes:
            audio_part = types.Part.from_bytes(data=audio.content, mime_type=audio.mime_type)
            result, usage = gemini.generate_structured_with_meta(
                contents=[
                    "Transcribe this field-sales audio faithfully without inventing unclear speech.",
                    audio_part,
                ],
                response_schema=GeminiTranscriptResponse,
                system_instruction=GEMINI_STT_SYSTEM_PROMPT,
                temperature=0.0,
            )
        else:
            client = gemini.get_sdk_client()
            temp_path: Optional[str] = None
            uploaded = None
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=f".{audio.audio_format}") as tmp:
                    tmp.write(audio.content)
                    temp_path = tmp.name
                uploaded = client.files.upload(
                    file=temp_path,
                    config=types.UploadFileConfig(mime_type=audio.mime_type),
                )
                result, usage = gemini.generate_structured_with_meta(
                    contents=[
                        "Transcribe this field-sales audio faithfully without inventing unclear speech.",
                        uploaded,
                    ],
                    response_schema=GeminiTranscriptResponse,
                    system_instruction=GEMINI_STT_SYSTEM_PROMPT,
                    temperature=0.0,
                )
            finally:
                if uploaded is not None:
                    try:
                        client.files.delete(name=uploaded.name)
                    except Exception:
                        logger.warning("Failed to delete transient Gemini file.")
                if temp_path and os.path.exists(temp_path):
                    try:
                        os.remove(temp_path)
                    except OSError:
                        pass

        self.last_usage_meta = usage
        model_used = usage.get("model_name", self.settings.gemini_model)
        return TranscriptData(
            **result.model_dump(
                exclude={"audio_duration_seconds", "stt_engine_used"}
            ),
            audio_duration_seconds=result.audio_duration_seconds or audio_duration,
            stt_engine_used=f"gemini:{model_used}",
            audio_filename=audio.filename,
            audio_format=audio.audio_format,
        )
