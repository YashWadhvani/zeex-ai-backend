"""Shared pytest fixtures for isolated SQLite DB, FastAPI TestClient, and synthetic audio."""

import io
import struct
import wave
from pathlib import Path
from typing import Generator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.main import create_app
from app.models.database import Base, get_db


def make_valid_wav_bytes(duration_ms: int = 100, sample_rate: int = 8000) -> bytes:
    """Generate a valid silent PCM WAV byte payload using stdlib wave."""
    buf = io.BytesIO()
    num_frames = int(sample_rate * (duration_ms / 1000.0))
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * num_frames)
    return buf.getvalue()


def make_valid_m4a_bytes() -> bytes:
    """Generate a minimal structurally valid M4A (ISO BMFF) container with ftyp, moov, mdat."""
    # ftyp box: size=24, type='ftyp', major='M4A ', minor=0, compat=['M4A ', 'isom']
    ftyp = struct.pack(">I4s4sI4s4s", 24, b"ftyp", b"M4A ", 0, b"M4A ", b"isom")
    # empty moov box (size=8) + small mdat box (size=16)
    moov = struct.pack(">I4s", 8, b"moov")
    mdat = struct.pack(">I4s", 16, b"mdat") + (b"\x00" * 8)
    return ftyp + moov + mdat


@pytest.fixture()
def db_session(tmp_path: Path) -> Generator[Session, None, None]:
    """Provide an isolated temporary SQLite database session per test."""
    db_file = tmp_path / "test_zeex.db"
    engine = create_engine(
        f"sqlite:///{db_file}",
        connect_args={"check_same_thread": False},
        future=True,
    )
    TestingSessionLocal = sessionmaker(
        autocommit=False,
        autoflush=False,
        bind=engine,
        class_=Session,
    )
    from app.models import entities  # noqa: F401

    Base.metadata.create_all(bind=engine)
    session = TestingSessionLocal()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


@pytest.fixture()
def client(db_session: Session) -> Generator[TestClient, None, None]:
    """Provide a FastAPI TestClient wired to the isolated test DB session."""
    app = create_app()

    def _override_get_db() -> Generator[Session, None, None]:
        yield db_session

    app.dependency_overrides[get_db] = _override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
