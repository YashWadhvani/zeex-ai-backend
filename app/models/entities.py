"""SQLAlchemy ORM entities for visit analysis and coaching implementation tracking."""

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.database import Base


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class VisitRecord(Base):
    """Persisted field-sales visit analysis record."""

    __tablename__ = "visits"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, index=True)
    representative_name: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
    retailer_name: Mapped[Optional[str]] = mapped_column(String(160), nullable=True)
    retailer_type: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)
    visit_date: Mapped[str] = mapped_column(String(32), nullable=False)

    audio_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    audio_format: Mapped[str] = mapped_column(String(16), nullable=False)
    audio_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)

    detected_language: Mapped[str] = mapped_column(String(80), nullable=False)
    transcript_json: Mapped[str] = mapped_column(Text, nullable=False)
    intelligence_json: Mapped[str] = mapped_column(Text, nullable=False)
    checklist_json: Mapped[str] = mapped_column(Text, nullable=False)
    coaching_json: Mapped[str] = mapped_column(Text, nullable=False)
    performance_metrics_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    visit_score: Mapped[float] = mapped_column(Float, nullable=False)
    earned_points: Mapped[float] = mapped_column(Float, nullable=False)
    applicable_points: Mapped[float] = mapped_column(Float, nullable=False)

    is_simulated: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=_utc_now,
        nullable=False,
    )

    coaching_implementations: Mapped[list["CoachingImplementationRecord"]] = relationship(
        back_populates="visit",
        cascade="all, delete-orphan",
    )


class CoachingImplementationRecord(Base):
    """Tracks follow-up implementation status for coaching recommendations."""

    __tablename__ = "coaching_implementations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, index=True)
    visit_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("visits.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    recommendation_id: Mapped[str] = mapped_column(String(64), nullable=False)
    representative_name: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
    activity_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    priority: Mapped[str] = mapped_column(String(16), nullable=False)
    identified_gap: Mapped[str] = mapped_column(Text, nullable=False)
    recommended_action: Mapped[str] = mapped_column(Text, nullable=False)
    implementation_status: Mapped[str] = mapped_column(
        String(32),
        default="PENDING",
        nullable=False,
    )
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    is_simulated: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=_utc_now,
        onupdate=_utc_now,
        nullable=False,
    )

    visit: Mapped[VisitRecord] = relationship(back_populates="coaching_implementations")
