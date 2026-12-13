"""Regression tests for Mock_Call_02 scenarios and strict analysis/scoring rules."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import speech_recognition as sr

from app.core.config import Settings
from app.models.schemas import (
    ChecklistEvaluationData,
    ChecklistStatus,
    CoachingPriority,
    CoachingStrength,
    ConversationIntelligenceData,
    GeminiChecklistAssessment,
    GeminiCoachingRecommendation,
    GeminiCoachingResponse,
    GeminiConversationAnalysisResponse,
    InformationType,
    InsightItem,
    InternalChecklistSubstatus,
    SegmentSpeakerAttribution,
    SpeakerRole,
    TranscriptData,
    TranscriptSegment,
)
from app.services.ai_analysis_service import AIAnalysisService
from app.services.audio_service import ValidatedAudio
from app.services.checklist_service import ChecklistService
from app.services.coaching_service import CoachingService
from app.services.gemini_client import GeminiClientWrapper
from app.services.transcription_service import TranscriptionService
from tests.conftest import make_valid_wav_bytes


def _mock_gemini_client(
    monkeypatch: pytest.MonkeyPatch,
    response_obj,
) -> Settings:
    settings = Settings(gemini_api_key="fake-test-key", gemini_model="gemini-2.5-flash")
    mock_sdk = MagicMock()
    mock_sdk.models.generate_content.return_value = SimpleNamespace(
        parsed=response_obj,
        text=response_obj.model_dump_json(),
    )
    monkeypatch.setattr("app.services.gemini_client.genai.Client", lambda api_key: mock_sdk)
    return settings


def test_order_proposal_with_delivery_commitment_detected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mock_Call_02 regression: proposal to send two boxes of 30g + tomorrow morning delivery."""
    transcript = TranscriptData(
        primary_language="English",
        speaker_identification_feasible=True,
        timestamps_preserved=True,
        segments=[
            TranscriptSegment(
                speaker=SpeakerRole.REPRESENTATIVE,
                start_timestamp="00:30",
                end_timestamp="00:40",
                text="I can send two boxes of 30g tomorrow morning if you want.",
            ),
            TranscriptSegment(
                speaker=SpeakerRole.RETAILER,
                start_timestamp="00:41",
                end_timestamp="00:45",
                text="Yes, please deliver tomorrow morning.",
            ),
        ],
        full_transcript=(
            "[00:30] Representative: I can send two boxes of 30g tomorrow morning if you want.\n"
            "[00:41] Retailer: Yes, please deliver tomorrow morning."
        ),
    )

    # Simulate LLM erroneously marking order_replenishment_opportunities as MISSED
    llm_response = GeminiConversationAnalysisResponse(
        speaker_attributions=[],
        conversation_intelligence=ConversationIntelligenceData(),
        checklist_assessments=[
            GeminiChecklistAssessment(
                activity_id="order_replenishment_opportunities",
                status=ChecklistStatus.MISSED,
                evidence=None,
                rationale="No formal order app entry.",
            )
        ],
    )
    settings = _mock_gemini_client(monkeypatch, llm_response)
    service = AIAnalysisService(gemini_client=GeminiClientWrapper(settings=settings))

    result = service.analyze_conversation(transcript, ChecklistService().activities)
    order_assessment = next(
        a for a in result.checklist_assessments if a.activity_id == "order_replenishment_opportunities"
    )
    assert order_assessment.status == ChecklistStatus.COVERED_AND_ANSWERED
    assert "30g" in (order_assessment.evidence or "")
    assert len(result.conversation_intelligence.order_replenishment_opportunities) >= 1
    assert len(result.conversation_intelligence.commitments) >= 1


def test_asking_if_scheme_exists_is_not_marked_covered() -> None:
    """Asking 'is there any scheme?' without communicating an actual scheme cannot score 1.0."""
    checklist_svc = ChecklistService()
    assessments = [
        GeminiChecklistAssessment(
            activity_id="promotional_schemes",
            status=ChecklistStatus.COVERED_AND_ANSWERED,
            evidence="[00:25] Retailer: Is there any scheme on this pack?",
            rationale="Scheme was mentioned.",
        )
    ]

    result = checklist_svc.evaluate(assessments)
    scheme_item = next(i for i in result.items if i.activity_id == "promotional_schemes")
    assert scheme_item.status == ChecklistStatus.DISCUSSED_BUT_INCOMPLETE
    assert scheme_item.points_earned == 0.5
    assert "does not communicate an active scheme" in (scheme_item.evidence_audit_note or "")


def test_monthly_sales_covered_as_movement_not_automatically_current_demand() -> None:
    """Monthly sell-through ('120 pieces a month') supports product_movement, not current_demand alone."""
    checklist_svc = ChecklistService()
    quote = "[01:05] Rep: How many pieces will you sell in a month? / [01:10] Retailer: Around 120 pieces a month."
    assessments = [
        GeminiChecklistAssessment(
            activity_id="current_demand",
            status=ChecklistStatus.COVERED_AND_ANSWERED,
            evidence=quote,
            rationale="Monthly volume discussed.",
        ),
        GeminiChecklistAssessment(
            activity_id="product_movement",
            status=ChecklistStatus.COVERED_AND_ANSWERED,
            evidence=quote,
            rationale="Monthly sell-through rate captured.",
        ),
    ]

    result = checklist_svc.evaluate(assessments)
    by_id = {i.activity_id: i for i in result.items}
    assert by_id["product_movement"].status == ChecklistStatus.COVERED_AND_ANSWERED
    assert by_id["current_demand"].status == ChecklistStatus.DISCUSSED_BUT_INCOMPLETE
    assert by_id["current_demand"].points_earned == 0.5


def test_omitted_competitor_activity_classified_as_missed_and_objections_as_not_applicable() -> None:
    """No competitor discussion -> MISSED (0 pts in denominator); no objections -> NOT_APPLICABLE (excluded)."""
    checklist_svc = ChecklistService()
    assessments = [
        GeminiChecklistAssessment(
            activity_id="competitor_activity",
            status=ChecklistStatus.NOT_APPLICABLE_OR_INSUFFICIENT_EVIDENCE,
            internal_substatus=InternalChecklistSubstatus.NOT_APPLICABLE,
            evidence=None,
            rationale="Competitor brands were not discussed on this call.",
        ),
        GeminiChecklistAssessment(
            activity_id="objections",
            status=ChecklistStatus.NOT_APPLICABLE_OR_INSUFFICIENT_EVIDENCE,
            internal_substatus=InternalChecklistSubstatus.NOT_APPLICABLE,
            evidence=None,
            rationale="Retailer raised no objections during the visit.",
        ),
    ]

    result = checklist_svc.evaluate(assessments)
    by_id = {i.activity_id: i for i in result.items}

    # Competitor activity MUST be reclassified to MISSED so score isn't inflated
    assert by_id["competitor_activity"].status == ChecklistStatus.MISSED
    assert by_id["competitor_activity"].internal_substatus == InternalChecklistSubstatus.MISSED
    assert by_id["competitor_activity"].max_applicable_points == 1.0
    assert by_id["competitor_activity"].points_earned == 0.0

    # Objections genuinely did not apply -> NOT_APPLICABLE excluded without marking provisional
    assert by_id["objections"].status == ChecklistStatus.NOT_APPLICABLE_OR_INSUFFICIENT_EVIDENCE
    assert by_id["objections"].internal_substatus == InternalChecklistSubstatus.NOT_APPLICABLE
    assert by_id["objections"].max_applicable_points == 0.0
    assert by_id["objections"].points_earned is None


def test_insufficient_evidence_flags_score_provisional_and_requires_human_review() -> None:
    """When INSUFFICIENT_EVIDENCE excludes items from denominator, score must be flagged provisional."""
    checklist_svc = ChecklistService()
    assessments = []
    for act in checklist_svc.activities:
        if act["id"] in ("pricing_concerns", "business_performance"):
            assessments.append(
                GeminiChecklistAssessment(
                    activity_id=act["id"],
                    status=ChecklistStatus.NOT_APPLICABLE_OR_INSUFFICIENT_EVIDENCE,
                    internal_substatus=InternalChecklistSubstatus.INSUFFICIENT_EVIDENCE,
                    evidence=None,
                    rationale="Audio segment was inaudible.",
                )
            )
        else:
            assessments.append(
                GeminiChecklistAssessment(
                    activity_id=act["id"],
                    status=ChecklistStatus.COVERED_AND_ANSWERED,
                    evidence=f"Clear evidence for {act['id']}",
                    rationale="Covered.",
                )
            )

    result = checklist_svc.evaluate(assessments)
    assert result.summary.applicable_points == 8.0
    assert result.summary.visit_score == 100.0
    assert result.summary.insufficient_evidence_count == 2
    assert result.summary.is_provisional_score is True
    assert result.summary.requires_human_review is True
    assert "Provisional score" in (result.summary.score_status_note or "")


def test_uncertain_product_quantities_flagged_and_never_treated_as_verified_facts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unclear quantities in STT must flag human review and prevent explicitly_stated claims."""
    mock_rec = MagicMock(spec=sr.Recognizer)
    mock_rec.record.return_value = sr.AudioData(b"\x01\x00" * 800, 8000, 2)
    mock_rec.recognize_google.return_value = {
        "alternative": [
            {"transcript": "send 2 boxes of 30g maybe 18 steps", "confidence": 0.73}
        ]
    }

    stt_svc = TranscriptionService(
        settings=Settings(stt_language="en-IN", stt_chunk_seconds=30),
        recognizer=mock_rec,
    )
    wav_bytes = make_valid_wav_bytes(duration_ms=1000)
    transcript = stt_svc.transcribe(
        ValidatedAudio(
            filename="uncertain_qty.wav",
            audio_format="wav",
            mime_type="audio/wav",
            size_bytes=len(wav_bytes),
            content=wav_bytes,
        )
    )
    assert transcript.segments[0].is_uncertain is True
    assert transcript.needs_human_review is True
    assert transcript.segments[0].speaker == SpeakerRole.UNKNOWN

    # Even if LLM tags the extracted quantity as explicitly_stated, AIAnalysisService downgrades to inferred
    llm_resp = GeminiConversationAnalysisResponse(
        speaker_attributions=[
            SegmentSpeakerAttribution(segment_index=0, speaker=SpeakerRole.UNKNOWN)
        ],
        conversation_intelligence=ConversationIntelligenceData(
            stock_availability=[
                InsightItem(
                    summary="Retailer has 18 strips left.",
                    information_type=InformationType.EXPLICITLY_STATED,
                    evidence="[00:00] send 2 boxes of 30g maybe 18 steps",
                    confidence_note=None,
                )
            ]
        ),
        checklist_assessments=[],
    )
    settings = _mock_gemini_client(monkeypatch, llm_resp)
    ai_svc = AIAnalysisService(gemini_client=GeminiClientWrapper(settings=settings))
    analysis = ai_svc.analyze_conversation(transcript, ChecklistService().activities)

    stock_item = analysis.conversation_intelligence.stock_availability[0]
    assert stock_item.information_type == InformationType.INFERRED
    assert "verify product names and quantities" in (stock_item.confidence_note or "").lower()


def test_coaching_includes_strengths_and_blocks_contradicting_missed_recommendations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Coaching must recognize covered strengths and never claim a covered item was missed."""
    checklist_svc = ChecklistService()
    assessments = [
        GeminiChecklistAssessment(
            activity_id="order_replenishment_opportunities",
            status=ChecklistStatus.COVERED_AND_ANSWERED,
            evidence="[00:30] I can send two boxes of 30g tomorrow morning.",
            rationale="Order and delivery commitment secured.",
        ),
        GeminiChecklistAssessment(
            activity_id="competitor_activity",
            status=ChecklistStatus.MISSED,
            evidence=None,
            rationale="Not discussed.",
        ),
    ]
    checklist = checklist_svc.evaluate(assessments, visit_id="v-coach-reg")

    # LLM erroneously recommends order_replenishment_opportunities as missed while omitting strengths
    llm_coaching = GeminiCoachingResponse(
        coaching_summary="Visit secured an order but skipped competitor check.",
        strengths=[],
        recommendations=[
            GeminiCoachingRecommendation(
                priority=CoachingPriority.HIGH,
                activity_id="order_replenishment_opportunities",
                identified_gap="Rep missed closing an order.",
                evidence="No order discussed.",
                recommended_action="Ask for an order next time.",
                reason="Increases revenue.",
                suggested_question="Would you like to order today?",
            ),
            GeminiCoachingRecommendation(
                priority=CoachingPriority.HIGH,
                activity_id="competitor_activity",
                identified_gap="Rep did not inquire about competitor brands.",
                evidence="Nothing mentioned.",
                recommended_action="Ask which competing brands are moving at the counter.",
                reason="Helps identify market threats.",
                suggested_question="Which competing products are customers asking for lately?",
            ),
        ],
    )
    settings = _mock_gemini_client(monkeypatch, llm_coaching)
    coaching_svc = CoachingService(gemini_client=GeminiClientWrapper(settings=settings))

    transcript = TranscriptData(
        primary_language="English",
        speaker_identification_feasible=True,
        timestamps_preserved=True,
        segments=[
            TranscriptSegment(
                speaker=SpeakerRole.REPRESENTATIVE,
                start_timestamp="00:30",
                end_timestamp="00:40",
                text="I can send two boxes of 30g tomorrow morning.",
            )
        ],
        full_transcript="[00:30] Representative: I can send two boxes of 30g tomorrow morning.",
    )
    coaching = coaching_svc.generate_coaching(
        transcript=transcript,
        intelligence=ConversationIntelligenceData(),
        checklist=checklist,
        visit_id="v-coach-reg",
    )

    # Contradicting recommendation for covered order_replenishment_opportunities must be filtered out
    rec_ids = [r.activity_id for r in coaching.recommendations]
    assert "order_replenishment_opportunities" not in rec_ids
    assert "competitor_activity" in rec_ids
    # Strengths must be populated from covered behaviors
    assert len(coaching.strengths) >= 1
    assert any(
        s.activity_id == "order_replenishment_opportunities" for s in coaching.strengths
    )
