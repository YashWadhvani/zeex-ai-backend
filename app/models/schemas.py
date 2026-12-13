"""Pydantic schemas for API requests, responses, and Gemini structured outputs."""

from datetime import datetime
from enum import Enum
from typing import Any, Generic, List, Optional, TypeVar

from pydantic import BaseModel, ConfigDict, Field

T = TypeVar("T")


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class SpeakerRole(str, Enum):
    REPRESENTATIVE = "representative"
    RETAILER = "retailer"
    UNKNOWN = "unknown"


class InformationType(str, Enum):
    EXPLICITLY_STATED = "explicitly_stated"
    INFERRED = "inferred"


class ChecklistStatus(str, Enum):
    COVERED_AND_ANSWERED = "COVERED_AND_ANSWERED"
    DISCUSSED_BUT_INCOMPLETE = "DISCUSSED_BUT_INCOMPLETE"
    MISSED = "MISSED"
    NOT_APPLICABLE_OR_INSUFFICIENT_EVIDENCE = "NOT_APPLICABLE_OR_INSUFFICIENT_EVIDENCE"


class InternalChecklistSubstatus(str, Enum):
    """Internal granularity separating genuinely not-applicable vs insufficient-evidence."""

    COVERED_AND_ANSWERED = "COVERED_AND_ANSWERED"
    DISCUSSED_BUT_INCOMPLETE = "DISCUSSED_BUT_INCOMPLETE"
    MISSED = "MISSED"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


class CoachingPriority(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class ImplementationStatus(str, Enum):
    PENDING = "PENDING"
    IN_PROGRESS = "IN_PROGRESS"
    IMPLEMENTED = "IMPLEMENTED"
    DISMISSED = "DISMISSED"


# ---------------------------------------------------------------------------
# Generic Response & Error Envelopes (Flutter-friendly)
# ---------------------------------------------------------------------------


class ErrorDetail(BaseModel):
    code: str = Field(..., description="Machine-readable error code")
    message: str = Field(..., description="Human-readable error message")
    details: Optional[Any] = Field(default=None, description="Optional validation details")


class ErrorResponse(BaseModel):
    success: bool = Field(default=False)
    error: ErrorDetail


class APIResponse(BaseModel, Generic[T]):
    success: bool = Field(default=True)
    message: str = Field(default="OK")
    data: T


# ---------------------------------------------------------------------------
# Health Schema
# ---------------------------------------------------------------------------


class HealthData(BaseModel):
    status: str = Field(..., examples=["healthy"])
    app_name: str
    version: str
    stt_provider: str = Field(default="groq")
    stt_engine: str = Field(default="groq-whisper")
    stt_model: str = Field(default="whisper-large-v3")
    stt_language: str = Field(default="en-IN")
    llm_provider: str = Field(default="auto")
    gemini_configured: bool
    gemini_model: str
    groq_configured: bool = Field(default=False)
    groq_llm_model: str = Field(default="llama-3.3-70b-versatile")
    database_status: str
    timestamp_utc: datetime


# ---------------------------------------------------------------------------
# Transcript Schemas (Gemini + API)
# ---------------------------------------------------------------------------


class TranscriptSegment(BaseModel):
    speaker: SpeakerRole = Field(
        default=SpeakerRole.UNKNOWN,
        description="Speaker role supported by audio/context evidence; 'unknown' if unclear.",
    )
    speaker_confidence_note: Optional[str] = Field(
        default=None,
        description="Brief cue supporting speaker assignment, or null.",
    )
    start_timestamp: Optional[str] = Field(
        default=None,
        description="MM:SS start timestamp if observable, else null.",
    )
    end_timestamp: Optional[str] = Field(
        default=None,
        description="MM:SS end timestamp if observable, else null.",
    )
    text: str = Field(
        ...,
        description="Verbatim spoken text; use [inaudible] for unclear speech.",
    )
    is_uncertain: bool = Field(
        default=False,
        description="True when acoustic/word confidence is low or segment contains [inaudible].",
    )
    confidence_score: Optional[float] = Field(
        default=None,
        description="Observed acoustic/word confidence score (0.0-1.0) if available, else null.",
    )
    uncertainty_reason: Optional[str] = Field(
        default=None,
        description="Reason this segment was flagged uncertain for human verification.",
    )


class GeminiTranscriptResponse(BaseModel):
    """Structured schema enforced on transcription output."""

    primary_language: str = Field(
        ...,
        description="Primary detected language (e.g. English, Hindi, Hinglish).",
    )
    secondary_languages: List[str] = Field(
        default_factory=list,
        description="Other languages detected in the recording, if any.",
    )
    speaker_identification_feasible: bool = Field(
        ...,
        description="True if representative vs retailer could be distinguished with evidence.",
    )
    timestamps_preserved: bool = Field(
        ...,
        description="True if reliable timestamps were observed in the audio.",
    )
    segments: List[TranscriptSegment] = Field(default_factory=list)
    full_transcript: str = Field(
        ...,
        description="Complete faithful transcript across segments.",
    )
    transcription_notes: Optional[str] = Field(
        default=None,
        description="Notes on audio quality, background noise, or unclear segments.",
    )
    audio_duration_seconds: Optional[float] = Field(
        default=None,
        description="Measured audio duration in seconds if available.",
    )
    language_confidence: Optional[float] = Field(
        default=None,
        description="Detected language confidence (0.0-1.0) if reported by STT engine.",
    )
    needs_human_review: bool = Field(
        default=False,
        description="True when low STT confidence or uncertain segments warrant human review.",
    )
    review_reasons: List[str] = Field(
        default_factory=list,
        description="Specific reasons human review is recommended.",
    )
    stt_engine_used: str = Field(
        default="speech_recognition:google_web_speech",
        description="STT engine used to produce the transcript.",
    )


class TranscriptData(GeminiTranscriptResponse):
    """API representation of visit transcript."""

    visit_id: Optional[str] = None
    audio_filename: Optional[str] = None
    audio_format: Optional[str] = None


# ---------------------------------------------------------------------------
# Conversation Intelligence & Checklist Evidence Schemas (Gemini + API)
# ---------------------------------------------------------------------------


class InsightItem(BaseModel):
    """Single intelligence finding with explicit vs inferred distinction."""

    summary: str = Field(..., description="Concise summary of the finding.")
    information_type: InformationType = Field(
        ...,
        description="Whether this was explicitly_stated or inferred from cues.",
    )
    evidence: Optional[str] = Field(
        default=None,
        description="Direct supporting quote or transcript reference, or null.",
    )
    confidence_note: Optional[str] = Field(
        default=None,
        description="Brief explanation if inferred or partially ambiguous.",
    )


class QuestionAnswerPair(BaseModel):
    """Question asked by the sales rep and corresponding retailer response if any."""

    question: str = Field(..., description="Question asked by the representative.")
    timestamp: Optional[str] = Field(default=None, description="MM:SS timestamp if available.")
    retailer_response: Optional[str] = Field(
        default=None,
        description="Retailer's response, or null if unanswered/inaudible.",
    )
    information_type: InformationType = Field(default=InformationType.EXPLICITLY_STATED)


class ConversationIntelligenceData(BaseModel):
    """All 14 structured conversation intelligence categories."""

    questions_asked: List[QuestionAnswerPair] = Field(default_factory=list)
    retailer_responses: List[InsightItem] = Field(default_factory=list)
    business_performance: List[InsightItem] = Field(default_factory=list)
    current_demand: List[InsightItem] = Field(default_factory=list)
    stock_availability: List[InsightItem] = Field(default_factory=list)
    competitor_activity: List[InsightItem] = Field(default_factory=list)
    pricing_concerns: List[InsightItem] = Field(default_factory=list)
    product_requirements: List[InsightItem] = Field(default_factory=list)
    promotional_schemes: List[InsightItem] = Field(default_factory=list)
    product_movement: List[InsightItem] = Field(default_factory=list)
    retailer_objections: List[InsightItem] = Field(default_factory=list)
    commitments: List[InsightItem] = Field(default_factory=list)
    order_replenishment_opportunities: List[InsightItem] = Field(default_factory=list)
    follow_up_requirements: List[InsightItem] = Field(default_factory=list)


class GeminiChecklistAssessment(BaseModel):
    """Gemini classification for a single checklist activity (no numeric score)."""

    activity_id: str = Field(..., description="Exact activity id from checklist config.")
    status: ChecklistStatus
    internal_substatus: Optional[InternalChecklistSubstatus] = Field(
        default=None,
        description="Internal separation between NOT_APPLICABLE and INSUFFICIENT_EVIDENCE.",
    )
    evidence: Optional[str] = Field(
        default=None,
        description="Direct supporting transcript quote/timestamp, or null if unavailable.",
    )
    rationale: str = Field(
        ...,
        description="Concise justification grounded strictly in the transcript.",
    )


class SegmentSpeakerAttribution(BaseModel):
    """Speaker role assignment for a Whisper transcript segment by index."""

    segment_index: int = Field(..., ge=0, description="0-based index of the Whisper segment.")
    speaker: SpeakerRole = Field(
        default=SpeakerRole.UNKNOWN,
        description="Assign 'representative' or 'retailer' ONLY when supported by context; otherwise 'unknown'.",
    )
    speaker_confidence_note: Optional[str] = Field(
        default=None,
        description="Short cue supporting speaker assignment, or null.",
    )


class GeminiConversationAnalysisResponse(BaseModel):
    """Combined Gemini structured output for speaker attribution, intelligence, and checklist classifications."""

    speaker_attributions: List[SegmentSpeakerAttribution] = Field(default_factory=list)
    conversation_intelligence: ConversationIntelligenceData
    checklist_assessments: List[GeminiChecklistAssessment]


# ---------------------------------------------------------------------------
# Deterministic Checklist Scoring Schemas
# ---------------------------------------------------------------------------


class ChecklistItemResult(BaseModel):
    activity_id: str
    order: int
    name: str
    description: str
    status: ChecklistStatus
    internal_substatus: Optional[InternalChecklistSubstatus] = Field(
        default=None,
        description="Internal detail distinguishing NOT_APPLICABLE from INSUFFICIENT_EVIDENCE.",
    )
    points_earned: Optional[float] = Field(
        default=None,
        description="1.0, 0.5, 0.0, or null when excluded from denominator.",
    )
    max_applicable_points: float = Field(
        ...,
        description="1.0 if included in denominator, 0.0 if excluded.",
    )
    evidence: Optional[str] = Field(
        default=None,
        description="Supporting transcript quote/timestamp, or null when unavailable.",
    )
    rationale: str
    evidence_audit_note: Optional[str] = Field(
        default=None,
        description="Audit note if evidence was missing, downgraded, or shared across items.",
    )


class ChecklistScoringSummary(BaseModel):
    visit_score: float = Field(..., description="Percentage score 0.0 to 100.0")
    earned_points: float
    applicable_points: float
    total_activities: int
    covered_count: int
    incomplete_count: int
    missed_count: int
    not_applicable_count: int
    insufficient_evidence_count: int = Field(
        default=0,
        description="Count of items internally classified as INSUFFICIENT_EVIDENCE.",
    )
    is_provisional_score: bool = Field(
        default=False,
        description="True when insufficient evidence materially affects the score denominator.",
    )
    requires_human_review: bool = Field(
        default=False,
        description="True when provisional score or transcript uncertainty requires human review.",
    )
    score_status_note: Optional[str] = Field(
        default=None,
        description="Explanation when score is provisional due to insufficient evidence.",
    )
    scoring_formula: str = Field(
        default="Visit Score = (Earned Points / Applicable Checklist Points) * 100"
    )


class ChecklistEvaluationData(BaseModel):
    visit_id: Optional[str] = None
    checklist_version: str
    summary: ChecklistScoringSummary
    items: List[ChecklistItemResult]
    gaps: List[ChecklistItemResult] = Field(
        default_factory=list,
        description="Activities marked MISSED or DISCUSSED_BUT_INCOMPLETE.",
    )


# ---------------------------------------------------------------------------
# Coaching Schemas (Gemini + API)
# ---------------------------------------------------------------------------


class GeminiCoachingRecommendation(BaseModel):
    priority: CoachingPriority
    activity_id: Optional[str] = Field(
        default=None,
        description="Checklist activity_id associated with this gap, or null.",
    )
    identified_gap: str
    evidence: Optional[str] = Field(
        default=None,
        description="Transcript quote or clear observation explaining the gap.",
    )
    recommended_action: str
    reason: str
    suggested_question: str = Field(
        ...,
        description="Actionable question the rep can ask on the next visit.",
    )


class CoachingStrength(BaseModel):
    activity_id: Optional[str] = Field(
        default=None,
        description="Checklist activity_id demonstrated well, or null.",
    )
    behavior: str = Field(..., description="Observed effective representative behavior.")
    evidence: str = Field(..., description="Verbatim transcript quote supporting the strength.")
    impact: str = Field(..., description="Why this behavior helped the visit.")


class GeminiCoachingResponse(BaseModel):
    coaching_summary: str = Field(
        ...,
        description="Brief executive coaching summary covering strengths and gaps.",
    )
    strengths: List[CoachingStrength] = Field(
        default_factory=list,
        description="Successful representative behaviors grounded in transcript evidence.",
    )
    recommendations: List[GeminiCoachingRecommendation] = Field(default_factory=list)


class CombinedVisitAnalysisResponse(GeminiConversationAnalysisResponse):
    """Single-call structured output combining intelligence, checklist, and draft coaching."""

    draft_coaching: Optional[GeminiCoachingResponse] = Field(
        default=None,
        description="Grounded coaching summary, strengths, and recommendations for missed/incomplete items.",
    )


class CoachingRecommendation(GeminiCoachingRecommendation):
    recommendation_id: str
    implementation_status: ImplementationStatus = Field(default=ImplementationStatus.PENDING)
    is_simulated: bool = Field(default=False)
    grounding_note: Optional[str] = Field(
        default=None,
        description="Notes whether facts vs suggestions were separated or ungrounded offer claims sanitized.",
    )


class CoachingData(BaseModel):
    visit_id: Optional[str] = None
    coaching_summary: str
    strengths: List[CoachingStrength] = Field(default_factory=list)
    total_recommendations: int
    high_priority_count: int
    medium_priority_count: int
    low_priority_count: int
    recommendations: List[CoachingRecommendation]


# ---------------------------------------------------------------------------
# Visit Composite Schemas
# ---------------------------------------------------------------------------


class VisitMetadata(BaseModel):
    visit_id: str
    representative_name: str
    retailer_name: Optional[str] = None
    retailer_type: Optional[str] = None
    visit_date: str
    audio_filename: str
    audio_format: str
    audio_size_bytes: int
    detected_language: str
    is_simulated: bool = False
    created_at: datetime


class TokenUsageSummary(BaseModel):
    prompt_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: Optional[float] = Field(
        default=None,
        description="USD cost computed only when actual token usage and pricing rates are configured; otherwise null.",
    )
    cost_note: str


class PerformanceMetricsData(BaseModel):
    audio_duration_seconds: Optional[float] = None
    transcription_time_seconds: float
    conversation_analysis_time_seconds: float
    checklist_evaluation_time_seconds: float
    coaching_generation_time_seconds: float
    total_processing_time_seconds: float
    stt_model_name: str
    llm_model_name: str
    token_usage: Optional[TokenUsageSummary] = None


class VisitAnalysisData(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    visit: VisitMetadata
    transcript: TranscriptData
    conversation_intelligence: ConversationIntelligenceData
    checklist: ChecklistEvaluationData
    coaching: CoachingData
    performance_metrics: Optional[PerformanceMetricsData] = None


class VisitListItem(BaseModel):
    """Lightweight visit summary item for Flutter recent-visits feeds."""

    visit_id: str
    representative_name: str
    retailer_name: Optional[str] = None
    retailer_type: Optional[str] = None
    visit_date: str
    audio_filename: str
    audio_format: str
    audio_duration_seconds: Optional[float] = None
    detected_language: str
    visit_score: float
    earned_points: float
    applicable_points: float
    covered_count: int
    incomplete_count: int
    missed_count: int
    not_applicable_count: int
    total_recommendations: int
    high_priority_count: int
    needs_human_review: bool = False
    is_simulated: bool = False
    created_at: datetime


class VisitListData(BaseModel):
    total_count: int
    limit: int
    offset: int
    visits: List[VisitListItem]


# ---------------------------------------------------------------------------
# Supervisor Intelligence Schemas
# ---------------------------------------------------------------------------


class VisitScorePoint(BaseModel):
    visit_id: str
    visit_date: str
    retailer_name: Optional[str] = None
    visit_score: float
    missed_activities: List[str] = Field(default_factory=list)
    is_simulated: bool = False


class RepeatedMissedActivity(BaseModel):
    activity_id: str
    activity_name: str
    missed_count: int
    incomplete_count: int
    total_gap_occurrences: int
    affected_representatives: List[str] = Field(default_factory=list)


class SupervisorCoachingItem(BaseModel):
    recommendation_id: str
    visit_id: str
    representative_name: str
    priority: CoachingPriority
    activity_id: Optional[str] = None
    identified_gap: str
    recommended_action: str
    suggested_question: str
    implementation_status: ImplementationStatus
    notes: Optional[str] = None
    is_simulated: bool = False


class ImplementationStatusBreakdown(BaseModel):
    pending: int = 0
    in_progress: int = 0
    implemented: int = 0
    dismissed: int = 0


class RepPerformanceSummary(BaseModel):
    representative_name: str
    total_visits: int
    live_visits: int
    simulated_visits: int
    average_visit_score: float
    latest_visit_score: float
    visit_scores: List[VisitScorePoint]
    repeated_missed_activities: List[RepeatedMissedActivity]
    coaching_recommendations: List[SupervisorCoachingItem]
    implementation_summary: ImplementationStatusBreakdown
    contains_simulated_data: bool = False


class SupervisorDashboardData(BaseModel):
    generated_at_utc: datetime
    total_visits: int
    live_visit_count: int
    simulated_visit_count: int
    overall_average_score: float
    simulation_notice: Optional[str] = None
    top_repeated_missed_activities: List[RepeatedMissedActivity]
    implementation_overview: ImplementationStatusBreakdown
    representatives: List[RepPerformanceSummary]
