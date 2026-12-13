"""Speech-to-Text service powered by the SpeechRecognition library."""

import logging
import os
import re
import shutil
import subprocess
import tempfile
import wave
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

import speech_recognition as sr

from app.core.config import Settings, get_settings
from app.core.exceptions import AIServiceError, AudioValidationError
from app.models.schemas import SpeakerRole, TranscriptData, TranscriptSegment
from app.services.audio_service import ValidatedAudio

logger = logging.getLogger(__name__)

LANGUAGE_PREFIX_MAP: Dict[str, str] = {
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


QUANTITY_OR_UNIT_PATTERN = re.compile(
    r"\b\d+\s*(?:ml|mg|gm|g|kg|l|boxes?|strips?|packs?|bottles?|pieces?|pcs|tablets?|capsules?)?\b",
    re.IGNORECASE,
)


def _format_mm_ss(seconds: Optional[float]) -> Optional[str]:
    if seconds is None or seconds < 0:
        return None
    total_seconds = int(round(seconds))
    minutes, secs = divmod(total_seconds, 60)
    return f"{minutes:02d}:{secs:02d}"


def _resolve_language_name(language_tag: Optional[str]) -> str:
    if not language_tag:
        return "English"
    base_code = language_tag.split("-")[0].strip().lower()
    return LANGUAGE_PREFIX_MAP.get(base_code, language_tag.strip())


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


class TranscriptionService:
    """Transcribes WAV and M4A recordings using Python's SpeechRecognition library."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        recognizer: Optional[sr.Recognizer] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._has_injected_recognizer = recognizer is not None
        if recognizer is not None:
            self._recognizer = recognizer
        else:
            self._recognizer = sr.Recognizer()
            self._recognizer.operation_timeout = 20
        self.last_usage_meta: Dict[str, Any] = {}

    @property
    def active_stt_model_label(self) -> str:
        return f"speech_recognition:google_web_speech({self.settings.stt_language})"

    def transcribe(self, audio: ValidatedAudio) -> TranscriptData:
        """Transcribe validated WAV/M4A audio via SpeechRecognition without permanent storage."""
        raw_temp_path: Optional[str] = None
        pcm_wav_path: Optional[str] = None

        try:
            with tempfile.NamedTemporaryFile(
                delete=False, suffix=f".{audio.audio_format}"
            ) as tmp:
                tmp.write(audio.content)
                raw_temp_path = tmp.name

            if audio.audio_format == "wav":
                # Use WAV directly when PCM-compatible; otherwise normalize via FFmpeg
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
                stt_engine_used=self.active_stt_model_label,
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
            stt_engine_used=self.active_stt_model_label,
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
        ratio = uncertain_count / len(segments)
        if ratio >= 0.20 or uncertain_count >= 1:
            return [
                f"{uncertain_count} of {len(segments)} transcript segments flagged as uncertain or [inaudible]; verify product names and numeric quantities."
            ]
        return []
