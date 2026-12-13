"""Dual-mode Speech-to-Text service supporting Groq Whisper (whisper-large-v3) and SpeechRecognition."""

import hashlib
import io
import logging
import math
import os
import re
import shutil
import subprocess
import tempfile
import wave
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

import speech_recognition as sr
from groq import APIConnectionError, APIStatusError, AuthenticationError, Groq, RateLimitError

from app.core.config import Settings, get_settings
from app.core.exceptions import AIServiceError, AudioValidationError, ConfigurationError
from app.models.schemas import SpeakerRole, TranscriptData, TranscriptSegment
from app.services.audio_service import ValidatedAudio

logger = logging.getLogger(__name__)

GROQ_MAX_DIRECT_UPLOAD_BYTES = 25 * 1024 * 1024

LANGUAGE_PREFIX_MAP: Dict[str, str] = {
    "en": "English",
    "english": "English",
    "hi": "Hindi",
    "hindi": "Hindi",
    "ta": "Tamil",
    "tamil": "Tamil",
    "te": "Telugu",
    "telugu": "Telugu",
    "mr": "Marathi",
    "marathi": "Marathi",
    "bn": "Bengali",
    "bengali": "Bengali",
    "gu": "Gujarati",
    "gujarati": "Gujarati",
    "kn": "Kannada",
    "kannada": "Kannada",
    "ml": "Malayalam",
    "malayalam": "Malayalam",
    "pa": "Punjabi",
    "punjabi": "Punjabi",
    "ur": "Urdu",
    "urdu": "Urdu",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "ar": "Arabic",
}

QUANTITY_OR_UNIT_PATTERN = re.compile(
    r"\b\d+\s*(?:ml|mg|gm|g|kg|l|boxes?|strips?|packs?|bottles?|pieces?|pcs|tablets?|capsules?)?\b",
    re.IGNORECASE,
)

# Cache resolved fallback Groq STT model per (configured_model, api_key_digest)
_resolved_groq_stt_cache: Dict[Tuple[str, str], str] = {}


def _format_mm_ss(seconds: Optional[float]) -> Optional[str]:
    if seconds is None or seconds < 0:
        return None
    total_seconds = int(round(seconds))
    minutes, secs = divmod(total_seconds, 60)
    return f"{minutes:02d}:{secs:02d}"


def _resolve_language_name(language_tag: Optional[str]) -> str:
    if not language_tag:
        return "English"
    cleaned = language_tag.strip().lower()
    if cleaned in LANGUAGE_PREFIX_MAP:
        return LANGUAGE_PREFIX_MAP[cleaned]
    base_code = cleaned.split("-")[0].strip()
    return LANGUAGE_PREFIX_MAP.get(base_code, language_tag.strip().title())


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _get_ffmpeg_executable() -> str:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        system_ffmpeg = shutil.which("ffmpeg")
        if system_ffmpeg:
            return system_ffmpeg
    raise AIServiceError(
        "FFmpeg executable is unavailable to convert M4A audio for SpeechRecognition.",
        status_code=500,
        error_code="FFMPEG_NOT_AVAILABLE",
    )


def _convert_to_pcm_wav(input_path: str, output_wav_path: str) -> None:
    ffmpeg_exe = _get_ffmpeg_executable()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-loglevel",
        "error",
        "-i",
        input_path,
        "-ar",
        "16000",
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        output_wav_path,
    ]
    try:
        subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
    except subprocess.CalledProcessError as exc:
        logger.warning("FFmpeg audio conversion failed: %s", exc.stderr)
        raise AudioValidationError(
            "Unable to decode uploaded audio into PCM WAV for SpeechRecognition.",
            status_code=400,
            error_code="AUDIO_DECODE_ERROR",
        ) from exc


def _read_wav_duration_seconds(wav_path: str) -> Optional[float]:
    try:
        with wave.open(wav_path, "rb") as wf:
            rate = wf.getframerate()
            if rate > 0:
                return round(wf.getnframes() / float(rate), 2)
    except Exception:
        return None
    return None


def _measure_wav_bytes_duration_seconds(audio: ValidatedAudio) -> Optional[float]:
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
    """Transcribes WAV/M4A recordings using Groq Whisper (default) or SpeechRecognition via STT_PROVIDER."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        recognizer: Optional[sr.Recognizer] = None,
        groq_client: Optional[Groq] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._has_injected_recognizer = recognizer is not None
        self._injected_groq_client = groq_client
        if recognizer is not None:
            self._recognizer = recognizer
        else:
            self._recognizer = sr.Recognizer()
            self._recognizer.operation_timeout = 20
        self.last_usage_meta: Dict[str, Any] = {}

    @property
    def active_stt_model_label(self) -> str:
        if self._has_injected_recognizer or (
            self._injected_groq_client is None
            and self.settings.stt_provider == "speech_recognition"
        ):
            return f"speech_recognition:google_web_speech({self.settings.stt_language})"
        return f"groq:{self.settings.groq_stt_model}"

    def transcribe(self, audio: ValidatedAudio) -> TranscriptData:
        """Route transcription to Groq Whisper or SpeechRecognition based on STT_PROVIDER."""
        if self._has_injected_recognizer:
            return self._transcribe_with_speech_recognition(audio)
        if self._injected_groq_client is not None:
            return self._transcribe_with_groq(audio)
        if self.settings.stt_provider == "speech_recognition":
            return self._transcribe_with_speech_recognition(audio)
        return self._transcribe_with_groq(audio)

    # ------------------------------------------------------------------
    # Groq Whisper STT (whisper-large-v3)
    # ------------------------------------------------------------------

    def _get_groq_client(self) -> Groq:
        if self._injected_groq_client is not None:
            return self._injected_groq_client
        if not self.settings.is_groq_configured:
            raise ConfigurationError(
                "GROQ_API_KEY is not configured. Set GROQ_API_KEY (or set STT_PROVIDER=speech_recognition).",
                error_code="GROQ_NOT_CONFIGURED",
            )
        return Groq(api_key=self.settings.groq_api_key)

    def _groq_stt_cache_key(self) -> Tuple[str, str]:
        digest = hashlib.sha256(self.settings.groq_api_key.encode("utf-8")).hexdigest()[:12]
        return (self.settings.groq_stt_model, digest)

    @staticmethod
    def _discover_groq_stt_models(groq_client: Groq, primary_model: str) -> List[str]:
        preferred = ("whisper-large-v3", "whisper-large-v3-turbo", "distil-whisper-large-v3-en")
        try:
            listed = groq_client.models.list()
            active_whisper = [
                getattr(m, "id", "")
                for m in (getattr(listed, "data", None) or [])
                if "whisper" in (getattr(m, "id", "") or "").lower()
            ]
            if active_whisper:
                ordered = [m for m in preferred if m in active_whisper and m != primary_model]
                for m in active_whisper:
                    if m != primary_model and m not in ordered:
                        ordered.append(m)
                return ordered[:3]
        except Exception:
            pass
        return [m for m in preferred if m != primary_model]

    def _transcribe_with_groq(self, audio: ValidatedAudio) -> TranscriptData:
        if audio.size_bytes > GROQ_MAX_DIRECT_UPLOAD_BYTES:
            raise AudioValidationError(
                "Audio file exceeds Groq direct upload limit of 25 MB.",
                status_code=413,
                error_code="AUDIO_FILE_TOO_LARGE",
            )

        client = self._get_groq_client()
        cache_key = self._groq_stt_cache_key()
        active_model = _resolved_groq_stt_cache.get(cache_key, self.settings.groq_stt_model)
        used_model = active_model
        response = None

        try:
            response = client.audio.transcriptions.create(
                file=(audio.filename, audio.content, audio.mime_type),
                model=active_model,
                response_format="verbose_json",
                timestamp_granularities=["segment"],
                temperature=0.0,
            )
        except AuthenticationError as exc:
            raise AIServiceError(
                "Groq API authentication failed. Please verify GROQ_API_KEY.",
                status_code=502,
                error_code="GROQ_AUTH_ERROR",
            ) from exc
        except RateLimitError as exc:
            raise AIServiceError(
                "Groq STT rate limit exceeded. Please retry shortly.",
                status_code=429,
                error_code="GROQ_RATE_LIMIT",
            ) from exc
        except APIStatusError as exc:
            status_code = getattr(exc, "status_code", None)
            if status_code == 404:
                candidates = self._discover_groq_stt_models(client, active_model)
                last_exc: Exception = exc
                for candidate in candidates:
                    try:
                        response = client.audio.transcriptions.create(
                            file=(audio.filename, audio.content, audio.mime_type),
                            model=candidate,
                            response_format="verbose_json",
                            timestamp_granularities=["segment"],
                            temperature=0.0,
                        )
                        used_model = candidate
                        _resolved_groq_stt_cache[cache_key] = candidate
                        logger.info(
                            "Resolved active Groq STT model '%s' (update GROQ_STT_MODEL to skip 404).",
                            candidate,
                        )
                        break
                    except (APIStatusError, RateLimitError, APIConnectionError) as retry_exc:
                        last_exc = retry_exc
                        continue
                if response is None:
                    raise AIServiceError(
                        f"Groq Whisper STT model '{active_model}' failed (status=404).",
                        status_code=502,
                        error_code="GROQ_STT_ERROR",
                        details={"model": active_model, "status_code": 404},
                    ) from last_exc
            else:
                logger.warning("Groq STT API error: status=%s", status_code)
                raise AIServiceError(
                    "Groq Whisper speech-to-text request failed.",
                    status_code=502,
                    error_code="GROQ_STT_ERROR",
                    details={"model": active_model, "status_code": status_code},
                ) from exc
        except APIConnectionError as exc:
            logger.warning("Groq STT connection error: %s", type(exc).__name__)
            raise AIServiceError(
                "Groq Whisper speech-to-text connection failed.",
                status_code=502,
                error_code="GROQ_STT_ERROR",
                details={"error_type": type(exc).__name__},
            ) from exc
        except Exception as exc:
            logger.exception("Unexpected error during Groq Whisper transcription")
            raise AIServiceError(
                "Groq Whisper speech-to-text processing failed.",
                status_code=502,
                error_code="GROQ_STT_ERROR",
                details={"error_type": type(exc).__name__},
            ) from exc

        raw_segments = _get_field(response, "segments", []) or []
        raw_text = (_get_field(response, "text", "") or "").strip()
        detected_lang = _resolve_language_name(_get_field(response, "language", None))

        raw_duration = _get_field(response, "duration", None)
        audio_duration = (
            round(float(raw_duration), 2)
            if isinstance(raw_duration, (int, float)) and raw_duration >= 0
            else _measure_wav_bytes_duration_seconds(audio)
        )

        segments: List[TranscriptSegment] = []
        lines: List[str] = []

        for seg in raw_segments:
            text = (_get_field(seg, "text", "") or "").strip()
            if not text:
                continue
            start_ts = _format_mm_ss(_get_field(seg, "start", None))
            end_ts = _format_mm_ss(_get_field(seg, "end", None))

            confidence_score, is_uncertain, uncertainty_reason = (
                self._evaluate_groq_segment_uncertainty(seg, text)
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

        if not segments and raw_text:
            has_qty = bool(QUANTITY_OR_UNIT_PATTERN.search(raw_text))
            has_inaudible = "[inaudible]" in raw_text.lower()
            segments.append(
                TranscriptSegment(
                    speaker=SpeakerRole.UNKNOWN,
                    speaker_confidence_note=None,
                    start_timestamp=None,
                    end_timestamp=None,
                    text=raw_text,
                    is_uncertain=has_inaudible or has_qty,
                    confidence_score=None,
                    uncertainty_reason=(
                        "Segment returned without timestamps or confidence; verify quantities/details."
                        if (has_inaudible or has_qty)
                        else None
                    ),
                )
            )
            lines.append(raw_text)

        stt_label = f"groq:{used_model}"
        if not segments:
            return TranscriptData(
                primary_language=detected_lang,
                secondary_languages=[],
                speaker_identification_feasible=False,
                timestamps_preserved=False,
                segments=[],
                full_transcript="[no intelligible speech detected]",
                transcription_notes=(
                    f"Transcribed via Groq ({used_model}). No intelligible speech segments were detected."
                ),
                audio_duration_seconds=audio_duration,
                language_confidence=None,
                needs_human_review=True,
                review_reasons=["No intelligible speech detected in recording."],
                stt_engine_used=stt_label,
                audio_filename=audio.filename,
                audio_format=audio.audio_format,
            )

        review_reasons = self._build_review_reasons(segments)
        needs_human_review = len(review_reasons) > 0
        review_note = (
            " Human review requested due to uncertain or inaudible segments."
            if needs_human_review
            else ""
        )

        return TranscriptData(
            primary_language=detected_lang,
            secondary_languages=[],
            speaker_identification_feasible=False,
            timestamps_preserved=any(s.start_timestamp is not None for s in segments),
            segments=segments,
            full_transcript="\n".join(lines),
            transcription_notes=f"Transcribed via Groq ({used_model}).{review_note}",
            audio_duration_seconds=audio_duration,
            language_confidence=None,
            needs_human_review=needs_human_review,
            review_reasons=review_reasons,
            stt_engine_used=stt_label,
            audio_filename=audio.filename,
            audio_format=audio.audio_format,
        )

    @staticmethod
    def _evaluate_groq_segment_uncertainty(
        seg: Any,
        text: str,
    ) -> Tuple[Optional[float], bool, Optional[str]]:
        reasons: List[str] = []
        confidence_score: Optional[float] = None

        avg_logprob = _get_field(seg, "avg_logprob", None)
        no_speech_prob = _get_field(seg, "no_speech_prob", None)

        if isinstance(avg_logprob, (int, float)):
            confidence_score = round(max(0.0, min(1.0, math.exp(float(avg_logprob)))), 4)

        has_quantities = bool(QUANTITY_OR_UNIT_PATTERN.search(text))

        if "[inaudible]" in text.lower():
            reasons.append("Contains unintelligible speech marker [inaudible].")
        if isinstance(avg_logprob, (int, float)) and avg_logprob < -0.75:
            reasons.append(f"Low segment acoustic log-probability ({avg_logprob:.2f}).")
        elif confidence_score is not None and confidence_score < 0.65:
            reasons.append(f"Low segment confidence ({confidence_score:.2f}).")
        elif has_quantities and confidence_score is not None and confidence_score < 0.78:
            reasons.append(
                f"Segment contains product quantities/numbers with moderate STT confidence ({confidence_score:.2f}); verify in audio."
            )
        if isinstance(no_speech_prob, (int, float)) and no_speech_prob > 0.6:
            reasons.append(f"Elevated non-speech probability ({no_speech_prob:.2f}).")

        is_uncertain = len(reasons) > 0
        return (
            confidence_score,
            is_uncertain,
            " ".join(reasons) if reasons else None,
        )

    # ------------------------------------------------------------------
    # SpeechRecognition STT (chunked WAV + FFmpeg M4A->WAV)
    # ------------------------------------------------------------------

    def _transcribe_with_speech_recognition(self, audio: ValidatedAudio) -> TranscriptData:
        raw_temp_path: Optional[str] = None
        pcm_wav_path: Optional[str] = None

        try:
            with tempfile.NamedTemporaryFile(
                delete=False, suffix=f".{audio.audio_format}"
            ) as tmp:
                tmp.write(audio.content)
                raw_temp_path = tmp.name

            if audio.audio_format == "wav":
                if _read_wav_duration_seconds(raw_temp_path) is not None:
                    pcm_wav_path = raw_temp_path
                else:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as wav_tmp:
                        pcm_wav_path = wav_tmp.name
                    _convert_to_pcm_wav(raw_temp_path, pcm_wav_path)
            else:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as wav_tmp:
                    pcm_wav_path = wav_tmp.name
                _convert_to_pcm_wav(raw_temp_path, pcm_wav_path)

            audio_duration = _read_wav_duration_seconds(pcm_wav_path)
            segments = self._transcribe_wav_in_chunks(pcm_wav_path, audio_duration)

        except (AudioValidationError, AIServiceError):
            raise
        except sr.RequestError as exc:
            logger.warning("SpeechRecognition request failed: %s", exc)
            raise AIServiceError(
                "SpeechRecognition service request failed.",
                status_code=502,
                error_code="STT_REQUEST_ERROR",
                details={"error_type": "RequestError"},
            ) from exc
        except Exception as exc:
            logger.exception("Unexpected error during SpeechRecognition transcription")
            raise AIServiceError(
                "SpeechRecognition processing failed.",
                status_code=502,
                error_code="STT_PROCESSING_ERROR",
                details={"error_type": type(exc).__name__},
            ) from exc
        finally:
            for path in {raw_temp_path, pcm_wav_path}:
                if path and os.path.exists(path):
                    try:
                        os.remove(path)
                    except OSError:
                        logger.warning("Failed to remove temporary audio file.")

        detected_lang = _resolve_language_name(self.settings.stt_language)
        intelligible_segments = [
            seg for seg in segments if seg.text.strip().lower() != "[inaudible]"
        ]

        stt_label = f"speech_recognition:google_web_speech({self.settings.stt_language})"
        if not intelligible_segments:
            return TranscriptData(
                primary_language=detected_lang,
                secondary_languages=[],
                speaker_identification_feasible=False,
                timestamps_preserved=False,
                segments=[],
                full_transcript="[no intelligible speech detected]",
                transcription_notes=(
                    f"Transcribed via SpeechRecognition ({self.settings.stt_language}). "
                    "No intelligible speech segments were detected."
                ),
                audio_duration_seconds=audio_duration,
                language_confidence=None,
                needs_human_review=True,
                review_reasons=["No intelligible speech detected in recording."],
                stt_engine_used=stt_label,
                audio_filename=audio.filename,
                audio_format=audio.audio_format,
            )

        lines = []
        for seg in segments:
            ts_prefix = f"[{seg.start_timestamp}] " if seg.start_timestamp else ""
            lines.append(f"{ts_prefix}{seg.text}")

        review_reasons = self._build_review_reasons(segments)
        needs_human_review = len(review_reasons) > 0
        review_note = (
            " Human review requested due to uncertain or inaudible segments."
            if needs_human_review
            else ""
        )

        return TranscriptData(
            primary_language=detected_lang,
            secondary_languages=[],
            speaker_identification_feasible=False,
            timestamps_preserved=any(s.start_timestamp is not None for s in segments),
            segments=segments,
            full_transcript="\n".join(lines),
            transcription_notes=(
                f"Transcribed via SpeechRecognition ({self.settings.stt_language}).{review_note}"
            ),
            audio_duration_seconds=audio_duration,
            language_confidence=None,
            needs_human_review=needs_human_review,
            review_reasons=review_reasons,
            stt_engine_used=stt_label,
            audio_filename=audio.filename,
            audio_format=audio.audio_format,
        )

    def _transcribe_wav_in_chunks(
        self,
        wav_path: str,
        total_duration: Optional[float],
    ) -> List[TranscriptSegment]:
        chunk_seconds = float(self.settings.stt_chunk_seconds)
        chunks: List[Tuple[Optional[str], Optional[str], sr.AudioData]] = []

        with sr.AudioFile(wav_path) as source:
            offset = 0.0
            while True:
                if total_duration is not None and offset >= total_duration:
                    break
                audio_data = self._recognizer.record(source, duration=chunk_seconds)
                if not getattr(audio_data, "frame_data", b""):
                    break

                chunk_end = (
                    min(total_duration, offset + chunk_seconds)
                    if total_duration is not None
                    else offset + chunk_seconds
                )
                chunks.append(
                    (_format_mm_ss(offset), _format_mm_ss(chunk_end), audio_data)
                )
                offset += chunk_seconds

        if not chunks:
            return []

        if self._has_injected_recognizer or len(chunks) == 1:
            recognized = [
                self._recognize_chunk(chunk_audio, recognizer=self._recognizer)
                for _, _, chunk_audio in chunks
            ]
        else:
            def _worker(chunk_audio: sr.AudioData) -> Tuple[str, Optional[float], bool, Optional[str]]:
                worker_rec = sr.Recognizer()
                worker_rec.operation_timeout = 20
                return self._recognize_chunk(chunk_audio, recognizer=worker_rec)

            max_workers = min(4, len(chunks))
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                recognized = list(executor.map(_worker, [c[2] for c in chunks]))

        segments: List[TranscriptSegment] = []
        for (start_ts, end_ts, _), (text, confidence, is_uncertain, uncertainty_reason) in zip(
            chunks, recognized
        ):
            segments.append(
                TranscriptSegment(
                    speaker=SpeakerRole.UNKNOWN,
                    speaker_confidence_note=None,
                    start_timestamp=start_ts,
                    end_timestamp=end_ts,
                    text=text,
                    is_uncertain=is_uncertain,
                    confidence_score=confidence,
                    uncertainty_reason=uncertainty_reason,
                )
            )

        return segments

    def _recognize_chunk(
        self,
        audio_data: sr.AudioData,
        *,
        recognizer: Optional[sr.Recognizer] = None,
    ) -> Tuple[str, Optional[float], bool, Optional[str]]:
        active_rec = recognizer or self._recognizer
        try:
            raw = active_rec.recognize_google(
                audio_data,
                language=self.settings.stt_language,
                show_all=True,
            )
        except sr.UnknownValueError:
            return (
                "[inaudible]",
                None,
                True,
                "SpeechRecognition could not recognize clear speech in this segment.",
            )

        if isinstance(raw, str):
            text = raw.strip()
            if not text:
                return (
                    "[inaudible]",
                    None,
                    True,
                    "SpeechRecognition returned empty text for this segment.",
                )
            return text, None, False, None

        if not isinstance(raw, dict) or not raw.get("alternative"):
            return (
                "[inaudible]",
                None,
                True,
                "SpeechRecognition returned no recognition alternatives for this segment.",
            )

        best = raw["alternative"][0]
        text = (best.get("transcript") or "").strip()
        if not text:
            return (
                "[inaudible]",
                None,
                True,
                "SpeechRecognition returned an empty transcript alternative.",
            )

        raw_conf = best.get("confidence")
        confidence = (
            round(float(raw_conf), 4)
            if isinstance(raw_conf, (int, float))
            else None
        )
        has_quantities = bool(QUANTITY_OR_UNIT_PATTERN.search(text))

        if confidence is not None and confidence < 0.70:
            return (
                text,
                confidence,
                True,
                f"Low SpeechRecognition confidence ({confidence:.2f}); verify product names, quantities, and timestamp window.",
            )
        if has_quantities and (confidence is None or confidence < 0.78):
            conf_label = f"{confidence:.2f}" if confidence is not None else "unavailable"
            return (
                text,
                confidence,
                True,
                f"Segment contains product quantities/numbers with STT confidence ({conf_label}); human verification required.",
            )
        return text, confidence, False, None

    @staticmethod
    def _build_review_reasons(segments: List[TranscriptSegment]) -> List[str]:
        uncertain_count = sum(1 for seg in segments if seg.is_uncertain)
        if uncertain_count == 0:
            return []
        return [
            f"{uncertain_count} of {len(segments)} transcript segments flagged as uncertain or [inaudible]; verify product names and numeric quantities."
        ]
