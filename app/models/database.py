"""SQLAlchemy database engine, session management, and initialization."""

from functools import lru_cache
from typing import Generator

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import get_settings


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy ORM models."""


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    """Create and cache the SQLAlchemy engine using configured DATABASE_URL."""
    settings = get_settings()
    connect_args = {}
    if settings.database_url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
    return create_engine(
        settings.database_url,
        connect_args=connect_args,
        future=True,
    )


@lru_cache(maxsize=1)
def get_session_factory() -> sessionmaker[Session]:
    """Return cached sessionmaker bound to the application engine."""
    return sessionmaker(
        autocommit=False,
        autoflush=False,
        bind=get_engine(),
        class_=Session,
    )


def init_db() -> None:
    """Create database tables and apply lightweight additive SQLite migrations."""
    # Ensure ORM entities are imported before metadata creation
    from app.models import entities  # noqa: F401

    engine = get_engine()
    Base.metadata.create_all(bind=engine)

    # Upgrade existing SQLite visits table safely without losing prior records
    if str(engine.url).startswith("sqlite"):
        with engine.begin() as conn:
            cols = {
                row[1]
                for row in conn.execute(text("PRAGMA table_info(visits)")).fetchall()
            }
            if cols and "performance_metrics_json" not in cols:
                conn.execute(
                    text("ALTER TABLE visits ADD COLUMN performance_metrics_json TEXT")
                )


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy session."""
    session_factory = get_session_factory()
    db = session_factory()
    try:
        yield db
    finally:
        db.close()
