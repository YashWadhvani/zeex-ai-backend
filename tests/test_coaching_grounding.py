"""Unit tests for evidence-grounded coaching and commercial-claim sanitization."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app.core.config import Settings
from app.models.schemas import (
    ChecklistEvaluationData,
    ChecklistItemResult,
    ChecklistScoringSummary,
    ChecklistStatus,
    CoachingPriority,
    ConversationIntelligenceData,
    GeminiCoachingRecommendation,
    GeminiCoachingResponse,
    SpeakerRole,
    TranscriptData,
    TranscriptSegment,
)
from app.services.coaching_service import CoachingService
from app.services.gemini_client import GeminiClientWrapper


def test_coaching_sanitizes_invented_promotional_scheme_and_keeps_original_transcript(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(gemini_api_key="fake-test-key", gemini_model="gemini-3.5-flash")
    mock_sdk_client = MagicMock()

    invented_response = GeminiCoachingResponse(
        coaching_summary="Rep missed presenting promotional schemes.",
        recommendations=[
            GeminiCoachingRecommendation(
                priority=CoachingPriority.HIGH,
                activity_id="promotional_schemes",
                identified_gap="Rep did not mention promotional schemes.",
                evidence="Hallucinated quote that should be overridden for MISSED",
                recommended_action="Offer our active trade scheme of 10+1 bonus units on Omnispray.",
                reason="Unlocking extra margin increases order volume.",
                suggested_question=(
                    "We have an active trade scheme on Omnispray this month—if you order 20 bottles "
                    "instead of 10, would you like bonus units?"
                ),
            )
        ],
    )
    mock_sdk_client.models.generate_content.return_value = SimpleNamespace(
        parsed=invented_response,
        text=invented_response.model_dump_json(),
        usage_metadata=SimpleNamespace(
            prompt_token_count=300,
            candidates_token_count=120,
            total_token_count=420,
        ),
    )
    monkeypatch.setattr("app.services.gemini_client.genai.Client", lambda api_key: mock_sdk_client)

    transcript = TranscriptData(
        primary_language="English",
        speaker_identification_feasible=True,
        timestamps_preserved=True,
        segments=[
            TranscriptSegment(
                speaker=SpeakerRole.RETAILER,
                start_timestamp="00:48",
                end_timestamp="00:52",
                text="Then better send me 10 more bottles of 55 ml.",
            )
        ],
        full_transcript="[00:48] Retailer: Then better send me 10 more bottles of 55 ml.",
    )
    missed_item = ChecklistItemResult(
        activity_id="promotional_schemes",
        order=7,
        name="Promotional schemes",
        description="Trade offers and discounts.",
        status=ChecklistStatus.MISSED,
        points_earned=0.0,
        max_applicable_points=1.0,
        evidence=None,
        rationale="Not discussed.",
    )
    checklist = ChecklistEvaluationData(
        visit_id="v-coach-1",
        checklist_version="1.0.0",
        summary=ChecklistScoringSummary(
            visit_score=0.0,
            earned_points=0.0,
            applicable_points=1.0,
            total_activities=1,
            covered_count=0,
            incomplete_count=0,
            missed_count=1,
            not_applicable_count=0,
        ),
        items=[missed_item],
        gaps=[missed_item],
    )

    service = CoachingService(gemini_client=GeminiClientWrapper(settings=settings))
    coaching, usage = service.generate_coaching_with_usage(
        transcript=transcript,
        intelligence=ConversationIntelligenceData(),
        checklist=checklist,
        visit_id="v-coach-1",
    )

    assert usage["total_tokens"] == 420
    rec = coaching.recommendations[0]
    assert rec.evidence == "No discussion observed in transcript for 'Promotional schemes'."
    assert "we have an active" not in rec.suggested_question.lower()
    assert "10+1" not in rec.recommended_action.lower()
    assert "bonus units" not in rec.suggested_question.lower()
    assert "Sanitized ungrounded commercial offer claim" in (rec.grounding_note or "")
