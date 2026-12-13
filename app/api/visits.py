"""Visit audio upload, analysis, and retrieval endpoints."""

import time
import uuid
from datetime import date
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile, status
from sqlalchemy.orm import Session

from app.api.dependencies import (
    get_ai_analysis_service,
    get_audio_service,
    get_checklist_service,
    get_coaching_service,
    get_performance_service,
    get_transcription_service,
)
from app.core.config import get_settings
from app.core.exceptions import ZeexBaseError
from app.models.database import get_db
from app.models.schemas import (
    APIResponse,
    ChecklistEvaluationData,
    CoachingData,
    PerformanceMetricsData,
    TokenUsageSummary,
    TranscriptData,
    VisitAnalysisData,
    VisitListData,
)
from app.services.ai_analysis_service import AIAnalysisService
from app.services.audio_service import AudioService
from app.services.checklist_service import ChecklistService
from app.services.coaching_service import CoachingService
from app.services.performance_service import PerformanceService
from app.services.transcription_service import TranscriptionService

router = APIRouter(prefix="/api/visits", tags=["Visits"])

PLACEHOLDER_VALUES = {
    "",
    "string",
    "null",
    "none",
    "n/a",
    "na",
    "undefined",
    "unknown",
}


def _clean_optional_text(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    cleaned = value.strip()
    if cleaned.lower() in PLACEHOLDER_VALUES:
        return None
    return cleaned


def _clean_representative_name(value: Optional[str]) -> str:
    cleaned = _clean_optional_text(value)
    return cleaned if cleaned is not None else "Field Representative"


def _clean_visit_date(value: Optional[str]) -> str:
    cleaned = _clean_optional_text(value)
    if cleaned is None:
        return date.today().isoformat()
    try:
        parsed = date.fromisoformat(cleaned)
        return parsed.isoformat()
    except ValueError as exc:
        raise ZeexBaseError(
            "Invalid visit_date format. Expected YYYY-MM-DD (or leave blank for today).",
            status_code=422,
            error_code="INVALID_VISIT_DATE",
        ) from exc


def _build_token_usage_summary(
    usage_records: list[Dict[str, Any]],
) -> Optional[TokenUsageSummary]:
    actual_records = [u for u in usage_records if u and u.get("has_usage_metadata")]
    if not actual_records:
        return None

    prompt_tokens = sum(int(u.get("prompt_tokens", 0) or 0) for u in actual_records)
    output_tokens = sum(int(u.get("output_tokens", 0) or 0) for u in actual_records)
    total_tokens = sum(int(u.get("total_tokens", 0) or 0) for u in actual_records)

    settings = get_settings()
    in_rate = settings.gemini_input_cost_per_1m_tokens
    out_rate = settings.gemini_output_cost_per_1m_tokens

    all_gemini = all(
        not str(u.get("model_name", "")).startswith("groq:") for u in actual_records
    )
    if all_gemini and in_rate is not None and out_rate is not None:
        cost = round(
            (prompt_tokens / 1_000_000.0) * in_rate
            + (output_tokens / 1_000_000.0) * out_rate,
            6,
        )
        return TokenUsageSummary(
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            estimated_cost_usd=cost,
            cost_note="Computed from actual Gemini usage_metadata and configured per-1M token rates.",
        )

    return TokenUsageSummary(
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        estimated_cost_usd=None,
        cost_note=(
            "Actual token usage recorded from API response; USD cost is null because "
            "model-specific USD rates are not configured for the active provider(s)."
        ),
    )


@router.post(
    "/analyze",
    response_model=APIResponse[VisitAnalysisData],
    status_code=status.HTTP_201_CREATED,
    summary="Analyze an uploaded field-sales visit recording",
    description=(
        "Accepts a WAV (.wav) or M4A (.m4a) audio recording via multipart/form-data, "
        "validates the audio, transcribes it with Python SpeechRecognition, "
        "sends the transcript to Gemini for speaker attribution and structured sales intelligence, "
        "evaluates the 10-activity sales checklist deterministically in Python, "
        "generates evidence-grounded AI coaching recommendations, records performance metrics, "
        "and persists the analysis in SQLite."
    ),
)
async def analyze_visit(
    audio: UploadFile = File(..., description="Recorded field-sales audio (.wav or .m4a)"),
    representative_name: Optional[str] = Form(
        default="Field Representative",
        max_length=120,
        description="Name of the sales representative",
    ),
    retailer_name: Optional[str] = Form(
        default=None,
        max_length=160,
        description="Optional retailer or pharmacy name (null if unknown)",
    ),
    retailer_type: Optional[str] = Form(
        default=None,
        max_length=80,
        description="Optional store category (null if unknown)",
    ),
    visit_date: Optional[str] = Form(
        default=None,
        max_length=32,
        description="Visit date (YYYY-MM-DD); defaults to today's date when blank",
    ),
    db: Session = Depends(get_db),
    audio_service: AudioService = Depends(get_audio_service),
    transcription_service: TranscriptionService = Depends(get_transcription_service),
    ai_analysis_service: AIAnalysisService = Depends(get_ai_analysis_service),
    checklist_service: ChecklistService = Depends(get_checklist_service),
    coaching_service: CoachingService = Depends(get_coaching_service),
    performance_service: PerformanceService = Depends(get_performance_service),
) -> APIResponse[VisitAnalysisData]:
    t_total_start = time.perf_counter()

    validated_audio = await audio_service.validate_upload(audio)
    visit_id = str(uuid.uuid4())
    resolved_visit_date = _clean_visit_date(visit_date)
    resolved_rep = _clean_representative_name(representative_name)
    resolved_retailer = _clean_optional_text(retailer_name)
    resolved_type = _clean_optional_text(retailer_type)

    t_stt_start = time.perf_counter()
    transcript = transcription_service.transcribe(validated_audio)
    stt_usage = getattr(transcription_service, "last_usage_meta", {}) or {}
    t_stt_seconds = round(time.perf_counter() - t_stt_start, 3)

    t_analysis_start = time.perf_counter()
    analysis_usage: Dict[str, Any] = {}
    if hasattr(ai_analysis_service, "analyze_conversation_with_usage"):
        try:
            ai_analysis, analysis_usage = ai_analysis_service.analyze_conversation_with_usage(
                transcript=transcript,
                checklist_activities=checklist_service.activities,
                include_coaching=True,
            )
        except TypeError:
            ai_analysis, analysis_usage = ai_analysis_service.analyze_conversation_with_usage(
                transcript=transcript,
                checklist_activities=checklist_service.activities,
            )
    else:
        ai_analysis = ai_analysis_service.analyze_conversation(
            transcript=transcript,
            checklist_activities=checklist_service.activities,
        )
    enriched_transcript = ai_analysis_service.apply_speaker_attributions(
        transcript,
        ai_analysis.speaker_attributions,
    )
    t_analysis_seconds = round(time.perf_counter() - t_analysis_start, 3)

    t_checklist_start = time.perf_counter()
    checklist_result = checklist_service.evaluate(
        ai_analysis.checklist_assessments,
        visit_id=visit_id,
        transcript_needs_review=enriched_transcript.needs_human_review,
    )
    t_checklist_seconds = round(time.perf_counter() - t_checklist_start, 4)

    t_coaching_start = time.perf_counter()
    coaching_usage: Dict[str, Any] = {}
    draft_coaching = getattr(ai_analysis, "draft_coaching", None)
    if draft_coaching is not None and hasattr(coaching_service, "finalize_from_draft"):
        coaching_result = coaching_service.finalize_from_draft(
            draft_coaching=draft_coaching,
            transcript=enriched_transcript,
            intelligence=ai_analysis.conversation_intelligence,
            checklist=checklist_result,
            visit_id=visit_id,
        )
    elif hasattr(coaching_service, "generate_coaching_with_usage"):
        coaching_result, coaching_usage = coaching_service.generate_coaching_with_usage(
            transcript=enriched_transcript,
            intelligence=ai_analysis.conversation_intelligence,
            checklist=checklist_result,
            visit_id=visit_id,
        )
    else:
        coaching_result = coaching_service.generate_coaching(
            transcript=enriched_transcript,
            intelligence=ai_analysis.conversation_intelligence,
            checklist=checklist_result,
            visit_id=visit_id,
        )
    t_coaching_seconds = round(time.perf_counter() - t_coaching_start, 3)
    t_total_seconds = round(time.perf_counter() - t_total_start, 3)

    settings = get_settings()
    llm_model_name = (
        analysis_usage.get("model_name")
        or coaching_usage.get("model_name")
        or settings.gemini_model
    )
    stt_model_name = getattr(
        enriched_transcript,
        "stt_engine_used",
        getattr(transcription_service, "active_stt_model_label", "faster-whisper"),
    )

    performance_metrics = PerformanceMetricsData(
        audio_duration_seconds=enriched_transcript.audio_duration_seconds,
        transcription_time_seconds=t_stt_seconds,
        conversation_analysis_time_seconds=t_analysis_seconds,
        checklist_evaluation_time_seconds=t_checklist_seconds,
        coaching_generation_time_seconds=t_coaching_seconds,
        total_processing_time_seconds=t_total_seconds,
        stt_model_name=stt_model_name,
        llm_model_name=llm_model_name,
        token_usage=_build_token_usage_summary([stt_usage, analysis_usage, coaching_usage]),
    )

    saved_visit = performance_service.save_visit_analysis(
        db,
        visit_id=visit_id,
        representative_name=resolved_rep,
        retailer_name=resolved_retailer,
        retailer_type=resolved_type,
        visit_date=resolved_visit_date,
        audio=validated_audio,
        transcript=enriched_transcript,
        intelligence=ai_analysis.conversation_intelligence,
        checklist=checklist_result,
        coaching=coaching_result,
        performance_metrics=performance_metrics,
    )

    return APIResponse(
        success=True,
        message="Visit audio analyzed successfully.",
        data=saved_visit,
    )


@router.get(
    "",
    response_model=APIResponse[VisitListData],
    summary="List all visits ordered newest-first (for Recent Visits)",
    description=(
        "Returns paginated visit summaries ordered by creation time descending, "
        "suitable for rendering a Recent Visits list in the Flutter app. "
        "Optionally filter by representative_name."
    ),
)
def list_visits(
    limit: int = Query(default=20, ge=1, le=100, description="Max visits to return"),
    offset: int = Query(default=0, ge=0, description="Pagination offset"),
    representative_name: Optional[str] = Query(
        default=None,
        description="Optional case-insensitive filter on representative name",
    ),
    db: Session = Depends(get_db),
    performance_service: PerformanceService = Depends(get_performance_service),
) -> APIResponse[VisitListData]:
    visit_list = performance_service.list_visits(
        db,
        limit=limit,
        offset=offset,
        representative_name=representative_name,
    )
    return APIResponse(
        success=True,
        message="Visits retrieved.",
        data=visit_list,
    )


@router.get(
    "/{visit_id}",
    response_model=APIResponse[VisitAnalysisData],
    summary="Retrieve full visit analysis by visit ID",
)
def get_visit(
    visit_id: str,
    db: Session = Depends(get_db),
    performance_service: PerformanceService = Depends(get_performance_service),
) -> APIResponse[VisitAnalysisData]:
    visit = performance_service.get_visit_analysis(db, visit_id)
    return APIResponse(success=True, message="Visit retrieved.", data=visit)


@router.get(
    "/{visit_id}/transcript",
    response_model=APIResponse[TranscriptData],
    summary="Retrieve visit transcript and speaker segments",
)
def get_visit_transcript(
    visit_id: str,
    db: Session = Depends(get_db),
    performance_service: PerformanceService = Depends(get_performance_service),
) -> APIResponse[TranscriptData]:
    transcript = performance_service.get_visit_transcript(db, visit_id)
    return APIResponse(success=True, message="Transcript retrieved.", data=transcript)


@router.get(
    "/{visit_id}/checklist",
    response_model=APIResponse[ChecklistEvaluationData],
    summary="Retrieve deterministic checklist evaluation and score breakdown",
)
def get_visit_checklist(
    visit_id: str,
    db: Session = Depends(get_db),
    performance_service: PerformanceService = Depends(get_performance_service),
) -> APIResponse[ChecklistEvaluationData]:
    checklist = performance_service.get_visit_checklist(db, visit_id)
    return APIResponse(success=True, message="Checklist retrieved.", data=checklist)


@router.get(
    "/{visit_id}/coaching",
    response_model=APIResponse[CoachingData],
    summary="Retrieve AI coaching recommendations for a visit",
)
def get_visit_coaching(
    visit_id: str,
    db: Session = Depends(get_db),
    performance_service: PerformanceService = Depends(get_performance_service),
) -> APIResponse[CoachingData]:
    coaching = performance_service.get_visit_coaching(db, visit_id)
    return APIResponse(success=True, message="Coaching retrieved.", data=coaching)
