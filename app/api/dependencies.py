"""FastAPI dependency factories for service injection and testing overrides."""

from app.services.ai_analysis_service import AIAnalysisService
from app.services.audio_service import AudioService
from app.services.checklist_service import ChecklistService
from app.services.coaching_service import CoachingService
from app.services.performance_service import PerformanceService
from app.services.transcription_service import TranscriptionService


def get_audio_service() -> AudioService:
    return AudioService()


def get_transcription_service() -> TranscriptionService:
    return TranscriptionService()


def get_ai_analysis_service() -> AIAnalysisService:
    return AIAnalysisService()


def get_checklist_service() -> ChecklistService:
    return ChecklistService()


def get_coaching_service() -> CoachingService:
    return CoachingService()


def get_performance_service() -> PerformanceService:
    return PerformanceService()
