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


def test_groq_whisper_segment_uncertainty_thresholds() -> None:
    """Normal Groq Whisper quantity segments (~0.75-0.77) stay certain; low-confidence (<0.70) flags review."""
    conf_ok, unc_ok, _ = TranscriptionService._evaluate_groq_segment_uncertainty(
        {"avg_logprob": -0.27, "no_speech_prob": 0.05},
        "Yeah, I think Parasip 650, I have 18 strips left.",
    )
    assert conf_ok is not None and conf_ok > 0.75
    assert unc_ok is False

    conf_low_qty, unc_low_qty, reason_qty = TranscriptionService._evaluate_groq_segment_uncertainty(
        {"avg_logprob": -0.45, "no_speech_prob": 0.05},
        "I think 25 tips left.",
    )
    assert conf_low_qty is not None and conf_low_qty < 0.70
    assert unc_low_qty is True
    assert "quantities" in (reason_qty or "").lower()

    _, unc_inaudible, reason_in = TranscriptionService._evaluate_groq_segment_uncertainty(
        {"avg_logprob": -0.20, "no_speech_prob": 0.05},
        "[inaudible] bottles left.",
    )
    assert unc_inaudible is True
    assert "[inaudible]" in (reason_in or "").lower()


def test_mock_call_01_checklist_and_speaker_continuity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mock_Call_01 regression: greeting roles harmonize and stock/product/movement/demand/order are checked."""
    segments = [
        TranscriptSegment(start_timestamp="00:00", end_timestamp="00:02", text="Hi Satya, Good morning."),
        TranscriptSegment(start_timestamp="00:02", end_timestamp="00:04", text="Hi Rajdeep, Good morning. How are you?"),
        TranscriptSegment(start_timestamp="00:12", end_timestamp="00:16", text="Let's quickly do a checkup."),
        TranscriptSegment(start_timestamp="00:16", end_timestamp="00:22", text="So how much Parasip 650 and Parasip 500 is there in stock right now?"),
        TranscriptSegment(start_timestamp="00:22", end_timestamp="00:27", text="Yeah, I think Parasip 650, I have 18 strips left."),
        TranscriptSegment(start_timestamp="00:35", end_timestamp="00:40", text="And what about this Omnispray? How many bottles of 55 ml are there?"),
        TranscriptSegment(start_timestamp="00:40", end_timestamp="00:46", text="Omnispray 50 ml I have 6 bottles left and 35 ml 4 bottles are left."),
        TranscriptSegment(start_timestamp="00:48", end_timestamp="00:52", text="Then better send me 10 more of 50 ml."),
        TranscriptSegment(start_timestamp="01:01", end_timestamp="01:09", text="I will add 10 bottles of 55 ml so roughly how many pieces will you sell in a month?"),
        TranscriptSegment(start_timestamp="01:09", end_timestamp="01:17", text="I think around 120 pieces a month I'll be selling."),
        TranscriptSegment(start_timestamp="01:17", end_timestamp="01:18", text="We'll order that in the app."),
        TranscriptSegment(start_timestamp="01:19", end_timestamp="01:20", text="Thank you, Satya."),
    ]
    transcript = TranscriptData(
        primary_language="English",
        speaker_identification_feasible=True,
        timestamps_preserved=True,
        segments=segments,
        full_transcript="\n".join(f"[{s.start_timestamp}] {s.text}" for s in segments),
    )

    # Simulate swapped greeting speakers and missed checklist outputs from LLM
    swapped_attributions = [
        SegmentSpeakerAttribution(segment_index=0, speaker=SpeakerRole.RETAILER),
        SegmentSpeakerAttribution(segment_index=1, speaker=SpeakerRole.REPRESENTATIVE),
        SegmentSpeakerAttribution(segment_index=10, speaker=SpeakerRole.REPRESENTATIVE),
        SegmentSpeakerAttribution(segment_index=11, speaker=SpeakerRole.RETAILER),
    ]
    checklist_svc = ChecklistService()
    missed_assessments = [
        GeminiChecklistAssessment(
            activity_id=act["id"],
            status=(
                ChecklistStatus.NOT_APPLICABLE_OR_INSUFFICIENT_EVIDENCE
                if act["id"] == "objections"
                else ChecklistStatus.MISSED
            ),
            internal_substatus=(
                InternalChecklistSubstatus.NOT_APPLICABLE
                if act["id"] == "objections"
                else InternalChecklistSubstatus.MISSED
            ),
            evidence=None,
            rationale="LLM missed it.",
        )
        for act in checklist_svc.activities
    ]
    llm_response = GeminiConversationAnalysisResponse(
        speaker_attributions=swapped_attributions,
        conversation_intelligence=ConversationIntelligenceData(),
        checklist_assessments=missed_assessments,
    )

    settings = _mock_gemini_client(monkeypatch, llm_response)
    ai_svc = AIAnalysisService(gemini_client=GeminiClientWrapper(settings=settings))
    analysis = ai_svc.analyze_conversation(transcript, checklist_svc.activities)

    attributed = ai_svc.apply_speaker_attributions(transcript, analysis.speaker_attributions)
    assert attributed.segments[0].speaker == SpeakerRole.REPRESENTATIVE
    assert attributed.segments[1].speaker == SpeakerRole.RETAILER
    assert attributed.segments[11].speaker == SpeakerRole.REPRESENTATIVE

    scored = checklist_svc.evaluate(analysis.checklist_assessments, visit_id="v-mock-01")
    by_id = {item.activity_id: item for item in scored.items}

    assert by_id["stock_availability"].status == ChecklistStatus.COVERED_AND_ANSWERED
    assert by_id["product_requirements"].status == ChecklistStatus.COVERED_AND_ANSWERED
    assert by_id["product_movement"].status == ChecklistStatus.COVERED_AND_ANSWERED
    assert by_id["order_replenishment_opportunities"].status == ChecklistStatus.COVERED_AND_ANSWERED
    assert by_id["current_demand"].status == ChecklistStatus.DISCUSSED_BUT_INCOMPLETE
    assert by_id["current_demand"].points_earned == 0.5
    assert by_id["objections"].status == ChecklistStatus.NOT_APPLICABLE_OR_INSUFFICIENT_EVIDENCE
    assert scored.summary.visit_score == 50.0


def test_groq_json_normalization_handles_checklist_aliases() -> None:
    """Groq JSON validator lifts aliased keys, human names, and shorthand statuses cleanly."""
    import json

    raw = json.dumps(
        {
            "speaker_attributions": [{"index": 0, "role": "representative"}],
            "conversation_intelligence": {},
            "checklist": [
                {
                    "name": "Stock availability",
                    "status": "COVERED",
                    "evidence": "[00:22] 18 strips left",
                    "rationale": "Stock checked.",
                },
                {
                    "id": "Objections",
                    "status": "NOT_APPLICABLE",
                    "rationale": "None raised.",
                },
            ],
        }
    )
    parsed = GeminiClientWrapper._validate_groq_json(raw, GeminiConversationAnalysisResponse)
    assert len(parsed.checklist_assessments) == 2
    assert parsed.checklist_assessments[0].status == ChecklistStatus.COVERED_AND_ANSWERED
    assert parsed.checklist_assessments[1].status == ChecklistStatus.NOT_APPLICABLE_OR_INSUFFICIENT_EVIDENCE
    assert parsed.checklist_assessments[1].internal_substatus == InternalChecklistSubstatus.NOT_APPLICABLE
    assert parsed.speaker_attributions[0].segment_index == 0
    assert parsed.speaker_attributions[0].speaker == SpeakerRole.REPRESENTATIVE


def test_checklist_never_collapses_to_all_na_on_clear_transcript(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even if LLM marks every item INSUFFICIENT_EVIDENCE or uses human names, clear transcripts stay accurate."""
    segments = [
        TranscriptSegment(start_timestamp="00:16", end_timestamp="00:22", text="So how much Parasip 650 and Parasip 500 is there in stock right now?"),
        TranscriptSegment(start_timestamp="00:22", end_timestamp="00:27", text="Yeah, I think Parasip 650, I have 18 strips left."),
        TranscriptSegment(start_timestamp="00:48", end_timestamp="00:52", text="Then better send me 10 more of 50 ml."),
        TranscriptSegment(start_timestamp="01:01", end_timestamp="01:09", text="I will add 10 bottles of 55 ml so roughly how many pieces will you sell in"),
        TranscriptSegment(start_timestamp="01:09", end_timestamp="01:17", text="a month I think around 120 pieces a month I'll be selling."),
        TranscriptSegment(start_timestamp="01:17", end_timestamp="01:18", text="We'll order that in the app."),
    ]
    transcript = TranscriptData(
        primary_language="English",
        speaker_identification_feasible=True,
        timestamps_preserved=True,
        segments=segments,
        full_transcript="\n".join(f"[{s.start_timestamp}] {s.text}" for s in segments),
    )

    checklist_svc = ChecklistService()
    all_na_assessments = [
        GeminiChecklistAssessment(
            activity_id=act["name"],  # human-readable name instead of canonical snake_case ID
            status=ChecklistStatus.NOT_APPLICABLE_OR_INSUFFICIENT_EVIDENCE,
            internal_substatus=InternalChecklistSubstatus.INSUFFICIENT_EVIDENCE,
            evidence=None,
            rationale="NA",
        )
        for act in checklist_svc.activities
    ]
    llm_response = GeminiConversationAnalysisResponse(
        speaker_attributions=[],
        conversation_intelligence=ConversationIntelligenceData(),
        checklist_assessments=all_na_assessments,
    )

    settings = _mock_gemini_client(monkeypatch, llm_response)
    ai_svc = AIAnalysisService(gemini_client=GeminiClientWrapper(settings=settings))
    analysis = ai_svc.analyze_conversation(transcript, checklist_svc.activities)
    scored = checklist_svc.evaluate(analysis.checklist_assessments, visit_id="v-no-all-na")
    by_id = {item.activity_id: item for item in scored.items}

    assert by_id["stock_availability"].status == ChecklistStatus.COVERED_AND_ANSWERED
    assert by_id["product_requirements"].status == ChecklistStatus.COVERED_AND_ANSWERED
    assert by_id["product_movement"].status == ChecklistStatus.COVERED_AND_ANSWERED
    assert by_id["order_replenishment_opportunities"].status == ChecklistStatus.COVERED_AND_ANSWERED
    assert by_id["current_demand"].status == ChecklistStatus.DISCUSSED_BUT_INCOMPLETE
    assert by_id["competitor_activity"].status == ChecklistStatus.MISSED
    assert by_id["objections"].status == ChecklistStatus.NOT_APPLICABLE_OR_INSUFFICIENT_EVIDENCE
    assert scored.summary.visit_score == 50.0


def test_gemini_provider_falls_back_to_groq_on_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When LLM_PROVIDER='gemini' and Groq is configured, Gemini errors fall back to Groq."""
    from app.core.exceptions import AIServiceError

    settings = Settings(
        llm_provider="gemini",
        gemini_api_key="fake-gemini-key",
        groq_api_key="fake-groq-key",
        groq_llm_model="llama-3.3-70b-versatile",
    )
    wrapper = GeminiClientWrapper(settings=settings)

    def _fail_gemini(**kwargs):
        raise AIServiceError("Simulated 503 outage", status_code=502, error_code="GEMINI_API_ERROR")

    expected_resp = GeminiConversationAnalysisResponse(
        speaker_attributions=[],
        conversation_intelligence=ConversationIntelligenceData(),
        checklist_assessments=[
            GeminiChecklistAssessment(
                activity_id="stock_availability",
                status=ChecklistStatus.COVERED_AND_ANSWERED,
                evidence="[00:20] In stock",
                rationale="Stock checked.",
            )
        ],
    )
    monkeypatch.setattr(wrapper, "_generate_with_gemini", _fail_gemini)
    monkeypatch.setattr(
        wrapper,
        "_generate_with_groq",
        lambda **kwargs: (expected_resp, {"model_name": "groq:llama-3.3-70b-versatile"}),
    )

    result, meta = wrapper.generate_structured_with_meta(
        contents="prompt",
        response_schema=GeminiConversationAnalysisResponse,
    )
    assert meta["model_name"].startswith("groq:")
    assert result.checklist_assessments[0].activity_id == "stock_availability"


def test_groq_combined_response_normalization_prevents_schema_error() -> None:
    """Groq CombinedVisitAnalysisResponse validator normalizes casing, strings, and nested wrappers."""
    import json
    from app.models.schemas import CombinedVisitAnalysisResponse, InformationType

    quirky_payload = json.dumps(
        {
            "response": {
                "speaker_attributions": {"0": "Sales Rep", "1": "Pharmacist"},
                "conversation_intelligence": {
                    "questions_asked": [{"q": "How many left?", "answer": "18 strips", "information_type": "explicit"}],
                    "stock_availability": ["18 strips Parasip 650 left"],
                    "product_requirements": {"summary": "10 more 50ml needed", "quote": "[00:48] send me 10", "information_type": "EXPLICIT"},
                },
                "checklist_assessments": {
                    "stock_availability": {"status": "COVERED", "internal_substatus": "partial", "evidence": ["[00:22] 18 strips"]},
                    "objections": "NA",
                },
                "coaching": {
                    "summary": "Good stock check, probe competitors.",
                    "strengths": [{"title": "Checked SKUs", "evidence": None}],
                    "recommendations": [
                        {
                            "priority": "high",
                            "activity_id": "competitor_activity",
                            "gap": "No competitor check",
                            "action": "Ask about rival sprays",
                            "suggested_question": None,
                        }
                    ],
                },
            }
        }
    )
    parsed = GeminiClientWrapper._validate_groq_json(quirky_payload, CombinedVisitAnalysisResponse)
    assert parsed.speaker_attributions[0].speaker == SpeakerRole.REPRESENTATIVE
    assert parsed.speaker_attributions[1].speaker == SpeakerRole.RETAILER
    assert parsed.conversation_intelligence.stock_availability[0].information_type == InformationType.INFERRED
    assert parsed.conversation_intelligence.product_requirements[0].information_type == InformationType.EXPLICITLY_STATED
    assert parsed.checklist_assessments[0].status == ChecklistStatus.COVERED_AND_ANSWERED
    assert parsed.checklist_assessments[0].internal_substatus == InternalChecklistSubstatus.DISCUSSED_BUT_INCOMPLETE
    assert parsed.checklist_assessments[1].status == ChecklistStatus.NOT_APPLICABLE_OR_INSUFFICIENT_EVIDENCE
    assert parsed.draft_coaching is not None
    assert parsed.draft_coaching.recommendations[0].priority == CoachingPriority.HIGH
    assert parsed.draft_coaching.strengths[0].behavior == "Checked SKUs"


def test_compact_groq_schema_hint_stays_under_token_budget() -> None:
    """Compact Groq schema hint must stay small so prompts + retries fit inside 8000 TPM caps."""
    from app.models.schemas import CombinedVisitAnalysisResponse

    hint = GeminiClientWrapper._build_compact_groq_schema_hint(CombinedVisitAnalysisResponse)
    assert len(hint) < 2000
    assert "checklist_assessments" in hint
    assert "conversation_intelligence" in hint
    assert "draft_coaching" in hint


def test_groq_graceful_fallback_when_checklist_omitted_after_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If Groq returns valid intelligence without checklist_assessments even after retry, fallback succeeds without 502."""
    import json
    from types import SimpleNamespace
    from app.models.schemas import CombinedVisitAnalysisResponse

    settings = Settings(
        llm_provider="groq",
        groq_api_key="fake-groq-key",
        groq_llm_model="openai/gpt-oss-120b",
    )
    wrapper = GeminiClientWrapper(settings=settings)

    no_checklist_payload = json.dumps(
        {
            "speaker_attributions": [{"segment_index": 0, "speaker": "representative"}],
            "conversation_intelligence": {
                "stock_availability": [
                    {
                        "summary": "18 strips of Parasip 650 left",
                        "information_type": "explicitly_stated",
                        "evidence": "[00:22] 18 strips left",
                    }
                ]
            },
        }
    )

    class _FakeCompletions:
        def __init__(self) -> None:
            self.calls = 0

        def create(self, **kwargs):
            self.calls += 1
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=no_checklist_payload))],
                usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50, total_tokens=150),
            )

    fake_groq = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    monkeypatch.setattr("app.services.gemini_client.Groq", lambda **kwargs: fake_groq)

    result, meta = wrapper.generate_structured_with_meta(
        contents="prompt",
        response_schema=CombinedVisitAnalysisResponse,
    )
    assert meta["model_name"] == "groq:openai/gpt-oss-120b"
    assert len(result.conversation_intelligence.stock_availability) == 1
    assert result.checklist_assessments == []






