"""Unit and endpoint tests for WAV and M4A audio upload validation."""

import asyncio
import io

import pytest
from fastapi.testclient import TestClient
from starlette.datastructures import Headers, UploadFile

from app.core.config import Settings
from app.core.exceptions import AudioValidationError
from app.services.audio_service import AudioService
from tests.conftest import make_valid_m4a_bytes, make_valid_wav_bytes


def _make_upload_file(filename: str, content: bytes, content_type: str) -> UploadFile:
    return UploadFile(
        file=io.BytesIO(content),
        filename=filename,
        headers=Headers({"content-type": content_type}),
    )


def test_valid_wav_upload_passes() -> None:
    service = AudioService()
    wav_bytes = make_valid_wav_bytes()
    upload = _make_upload_file("visit_01.wav", wav_bytes, "audio/wav")

    validated = asyncio.run(service.validate_upload(upload))
    assert validated.audio_format == "wav"
    assert validated.mime_type == "audio/wav"
    assert validated.size_bytes == len(wav_bytes)


def test_valid_m4a_upload_passes() -> None:
    service = AudioService()
    m4a_bytes = make_valid_m4a_bytes()
    upload = _make_upload_file("visit_02.m4a", m4a_bytes, "audio/x-m4a")

    validated = asyncio.run(service.validate_upload(upload))
    assert validated.audio_format == "m4a"
    assert validated.mime_type == "audio/m4a"
    assert validated.size_bytes == len(m4a_bytes)


def test_empty_file_raises_validation_error() -> None:
    service = AudioService()
    upload = _make_upload_file("empty.wav", b"", "audio/wav")

    with pytest.raises(AudioValidationError) as exc_info:
        asyncio.run(service.validate_upload(upload))
    assert exc_info.value.status_code == 400
    assert exc_info.value.error_code == "EMPTY_AUDIO_FILE"


def test_unsupported_extension_raises_415() -> None:
    service = AudioService()
    upload = _make_upload_file("recording.mp3", b"ID3dummy", "audio/mpeg")

    with pytest.raises(AudioValidationError) as exc_info:
        asyncio.run(service.validate_upload(upload))
    assert exc_info.value.status_code == 415
    assert exc_info.value.error_code == "UNSUPPORTED_AUDIO_FORMAT"


def test_corrupted_wav_header_rejected() -> None:
    service = AudioService()
    upload = _make_upload_file("bad.wav", b"NOT_A_RIFF_WAVE_FILE_" * 5, "audio/wav")

    with pytest.raises(AudioValidationError) as exc_info:
        asyncio.run(service.validate_upload(upload))
    assert exc_info.value.status_code == 400
    assert exc_info.value.error_code == "CORRUPTED_AUDIO_FILE"


def test_corrupted_m4a_rejected() -> None:
    service = AudioService()
    upload = _make_upload_file("bad.m4a", b"random_corrupted_bytes_1234567890", "audio/m4a")

    with pytest.raises(AudioValidationError) as exc_info:
        asyncio.run(service.validate_upload(upload))
    assert exc_info.value.status_code == 400
    assert exc_info.value.error_code == "CORRUPTED_AUDIO_FILE"


def test_oversized_audio_rejected_with_413() -> None:
    settings = Settings(max_audio_size_mb=1)
    service = AudioService(settings=settings)
    oversized = make_valid_wav_bytes() + (b"\x00" * (1024 * 1024 + 100))
    upload = _make_upload_file("huge.wav", oversized, "audio/wav")

    with pytest.raises(AudioValidationError) as exc_info:
        asyncio.run(service.validate_upload(upload))
    assert exc_info.value.status_code == 413
    assert exc_info.value.error_code == "AUDIO_FILE_TOO_LARGE"


def test_analyze_endpoint_missing_audio_returns_422(client: TestClient) -> None:
    response = client.post(
        "/api/visits/analyze",
        data={"representative_name": "Rohan"},
    )
    assert response.status_code == 422
    body = response.json()
    assert body["success"] is False
    assert body["error"]["code"] == "VALIDATION_ERROR"


def test_analyze_endpoint_invalid_wav_returns_400(client: TestClient) -> None:
    response = client.post(
        "/api/visits/analyze",
        data={"representative_name": "Rohan"},
        files={"audio": ("corrupt.wav", b"not-a-valid-wav-payload", "audio/wav")},
    )
    assert response.status_code == 400
    body = response.json()
    assert body["success"] is False
    assert body["error"]["code"] == "CORRUPTED_AUDIO_FILE"
