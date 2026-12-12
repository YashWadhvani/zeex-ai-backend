"""Audio upload validation for WAV and M4A field-sales recordings."""

import io
import struct
import wave
from dataclasses import dataclass
from pathlib import Path

from fastapi import UploadFile

from app.core.config import Settings, get_settings
from app.core.exceptions import AudioValidationError

SUPPORTED_EXTENSIONS = {".wav", ".m4a"}

WAV_MIME_TYPES = {
    "audio/wav",
    "audio/x-wav",
    "audio/wave",
    "audio/vnd.wave",
    "application/octet-stream",
}

M4A_MIME_TYPES = {
    "audio/m4a",
    "audio/x-m4a",
    "audio/mp4",
    "audio/mp4a-latm",
    "audio/aac",
    "application/octet-stream",
}

VALID_ISOBMFF_BRANDS = {
    b"M4A ",
    b"M4B ",
    b"M4P ",
    b"mp42",
    b"mp41",
    b"isom",
    b"iso2",
    b"3gp4",
    b"3gp5",
    b"3gp6",
    b"qt  ",
}


@dataclass(frozen=True)
class ValidatedAudio:
    """Validated in-memory audio payload ready for transient Gemini processing."""

    filename: str
    audio_format: str
    mime_type: str
    size_bytes: int
    content: bytes


class AudioService:
    """Validates uploaded WAV and M4A recordings without storing them permanently."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    async def validate_upload(self, file: UploadFile) -> ValidatedAudio:
        """Read and validate an uploaded audio file (extension, MIME, size, and binary header)."""
        if file is None or not file.filename or not file.filename.strip():
            raise AudioValidationError(
                "No audio file was provided. Please upload a .wav or .m4a file.",
                status_code=400,
                error_code="MISSING_AUDIO_FILE",
            )

        safe_filename = Path(file.filename).name
        extension = Path(safe_filename).suffix.lower()
        if extension not in SUPPORTED_EXTENSIONS:
            raise AudioValidationError(
                f"Unsupported audio format '{extension or 'unknown'}'. Only WAV (.wav) and M4A (.m4a) files are supported.",
                status_code=415,
                error_code="UNSUPPORTED_AUDIO_FORMAT",
            )

        content_type = (file.content_type or "").split(";")[0].strip().lower()
        self._validate_mime_type(extension, content_type)

        raw_bytes = await self._read_bounded_bytes(file)
        if len(raw_bytes) == 0:
            raise AudioValidationError(
                "Uploaded audio file is empty (0 bytes).",
                status_code=400,
                error_code="EMPTY_AUDIO_FILE",
            )

        if extension == ".wav":
            self._validate_wav_bytes(raw_bytes)
            canonical_mime = "audio/wav"
            audio_format = "wav"
        else:
            self._validate_m4a_bytes(raw_bytes)
            canonical_mime = "audio/m4a"
            audio_format = "m4a"

        return ValidatedAudio(
            filename=safe_filename,
            audio_format=audio_format,
            mime_type=canonical_mime,
            size_bytes=len(raw_bytes),
            content=raw_bytes,
        )

    async def _read_bounded_bytes(self, file: UploadFile) -> bytes:
        max_bytes = self.settings.max_audio_size_bytes
        chunk_size = 1024 * 1024  # 1 MB chunks
        buffer = bytearray()

        while True:
            chunk = await file.read(chunk_size)
            if not chunk:
                break
            buffer.extend(chunk)
            if len(buffer) > max_bytes:
                raise AudioValidationError(
                    f"Audio file exceeds the maximum allowed size of {self.settings.max_audio_size_mb} MB.",
                    status_code=413,
                    error_code="AUDIO_FILE_TOO_LARGE",
                )

        return bytes(buffer)

    @staticmethod
    def _validate_mime_type(extension: str, content_type: str) -> None:
        if not content_type:
            return
        allowed = WAV_MIME_TYPES if extension == ".wav" else M4A_MIME_TYPES
        if content_type not in allowed:
            raise AudioValidationError(
                f"Content-Type '{content_type}' does not match expected {extension.upper()} audio format.",
                status_code=415,
                error_code="INVALID_MIME_TYPE",
            )

    @staticmethod
    def _validate_wav_bytes(data: bytes) -> None:
        if len(data) < 44:
            raise AudioValidationError(
                "Corrupted or truncated WAV file: header is shorter than 44 bytes.",
                status_code=400,
                error_code="CORRUPTED_AUDIO_FILE",
            )

        if data[0:4] != b"RIFF" or data[8:12] != b"WAVE":
            raise AudioValidationError(
                "Invalid or corrupted WAV file: missing RIFF/WAVE signature.",
                status_code=400,
                error_code="CORRUPTED_AUDIO_FILE",
            )

        riff_size = struct.unpack_from("<I", data, 4)[0]
        if riff_size < 36:
            raise AudioValidationError(
                "Corrupted WAV file: invalid RIFF chunk size.",
                status_code=400,
                error_code="CORRUPTED_AUDIO_FILE",
            )

        # Walk RIFF subchunks to verify 'fmt ' and 'data' chunks exist
        offset = 12
        has_fmt = False
        has_data = False
        audio_format_code = None

        while offset + 8 <= len(data):
            chunk_id = data[offset : offset + 4]
            chunk_size = struct.unpack_from("<I", data, offset + 4)[0]
            payload_start = offset + 8
            payload_end = payload_start + chunk_size

            if chunk_id == b"fmt ":
                if chunk_size < 16 or payload_end > len(data):
                    raise AudioValidationError(
                        "Corrupted WAV file: malformed fmt chunk.",
                        status_code=400,
                        error_code="CORRUPTED_AUDIO_FILE",
                    )
                audio_format_code = struct.unpack_from("<H", data, payload_start)[0]
                channels = struct.unpack_from("<H", data, payload_start + 2)[0]
                sample_rate = struct.unpack_from("<I", data, payload_start + 4)[0]
                if channels == 0 or sample_rate == 0:
                    raise AudioValidationError(
                        "Corrupted WAV file: invalid channel count or sample rate.",
                        status_code=400,
                        error_code="CORRUPTED_AUDIO_FILE",
                    )
                has_fmt = True
            elif chunk_id == b"data":
                if chunk_size == 0 or payload_start >= len(data):
                    raise AudioValidationError(
                        "Corrupted or empty WAV file: audio data chunk contains no samples.",
                        status_code=400,
                        error_code="CORRUPTED_AUDIO_FILE",
                    )
                has_data = True

            # Subchunks are word-aligned (padded to even byte boundary)
            step = chunk_size + (chunk_size % 2)
            offset = payload_start + step

        if not has_fmt or not has_data:
            raise AudioValidationError(
                "Corrupted WAV file: missing required fmt or data audio chunk.",
                status_code=400,
                error_code="CORRUPTED_AUDIO_FILE",
            )

        # For standard PCM WAV (format 1), also verify via Python's stdlib wave parser
        if audio_format_code == 1:
            try:
                with wave.open(io.BytesIO(data), "rb") as wf:
                    if wf.getnframes() == 0:
                        raise AudioValidationError(
                            "WAV file contains zero audio frames.",
                            status_code=400,
                            error_code="CORRUPTED_AUDIO_FILE",
                        )
            except AudioValidationError:
                raise
            except wave.Error as exc:
                raise AudioValidationError(
                    "Corrupted PCM WAV file: unable to parse audio frames.",
                    status_code=400,
                    error_code="CORRUPTED_AUDIO_FILE",
                ) from exc

    @staticmethod
    def _validate_m4a_bytes(data: bytes) -> None:
        if len(data) < 24:
            raise AudioValidationError(
                "Corrupted or truncated M4A file: file is too small to contain valid audio atoms.",
                status_code=400,
                error_code="CORRUPTED_AUDIO_FILE",
            )

        if data[4:8] != b"ftyp":
            raise AudioValidationError(
                "Invalid or corrupted M4A file: missing ISO BMFF 'ftyp' header.",
                status_code=400,
                error_code="CORRUPTED_AUDIO_FILE",
            )

        ftyp_size = struct.unpack_from(">I", data, 0)[0]
        if ftyp_size < 16 or ftyp_size >= len(data):
            raise AudioValidationError(
                "Corrupted or truncated M4A file: invalid 'ftyp' box size or missing media payload.",
                status_code=400,
                error_code="CORRUPTED_AUDIO_FILE",
            )

        major_brand = data[8:12]
        if major_brand not in VALID_ISOBMFF_BRANDS:
            # Also check compatible brands list inside the ftyp box before rejecting
            compat_brands_bytes = data[16:ftyp_size]
            compat_brands = {
                compat_brands_bytes[i : i + 4]
                for i in range(0, len(compat_brands_bytes) - 3, 4)
            }
            if not (compat_brands & VALID_ISOBMFF_BRANDS):
                raise AudioValidationError(
                    "Invalid M4A container brand: file does not appear to be a valid M4A/MP4 audio recording.",
                    status_code=400,
                    error_code="CORRUPTED_AUDIO_FILE",
                )

        # Verify presence of standard MP4/M4A top-level media atoms ('moov' or 'mdat')
        offset = ftyp_size
        found_media_atom = False
        while offset + 8 <= len(data):
            box_size = struct.unpack_from(">I", data, offset)[0]
            box_type = data[offset + 4 : offset + 8]
            if box_type in (b"moov", b"mdat", b"moof"):
                found_media_atom = True
                break
            if box_size == 0:
                break
            if box_size == 1:
                if offset + 16 > len(data):
                    break
                box_size = struct.unpack_from(">Q", data, offset + 8)[0]
            if box_size < 8:
                raise AudioValidationError(
                    "Corrupted M4A file: malformed container atom size.",
                    status_code=400,
                    error_code="CORRUPTED_AUDIO_FILE",
                )
            offset += box_size

        if not found_media_atom:
            raise AudioValidationError(
                "Corrupted M4A file: missing media container atoms (moov/mdat).",
                status_code=400,
                error_code="CORRUPTED_AUDIO_FILE",
            )
