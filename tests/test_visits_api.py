"""End-to-end API tests for visit analysis, retrieval endpoints, and supervisor dashboard."""

from datetime import date
from typing import Any, Dict, List

from fastapi.testclient import TestClient

from app.api.dependencies import (
    get_ai_analysis_service,
    get_coaching_service,
    get_transcription_service,
)
from app.models.schemas import (
    APIResponse,
    ChecklistEvaluationData,
    ChecklistStatus,
    CoachingData,
    CoachingPriority,
    CoachingRecommendation,
    ConversationIntelligenceData,
    GeminiChecklistAssessment,
    GeminiConversationAnalysisResponse,
    ImplementationStatus,
    InformationType,
    InsightItem,
    QuestionAnswerPair,
    SegmentSpeakerAttribution,
    SpeakerRole,
    SupervisorDashboardData,
    TranscriptData,
    TranscriptSegment,
    VisitAnalysisData,
    VisitListData,
)
from app.services.ai_analysis_service import AIAnalysisService
from app.services.audio_service import ValidatedAudio
from app.services.checklist_service import ChecklistService
from tests.conftest import make_valid_m4a_bytes, make_valid_wav_bytes


class FakeTranscriptionService:
    """Simulates raw Whisper STT output before Gemini speaker attribution."""

    def transcribe(self, audio: ValidatedAudio) -> TranscriptData:
        return TranscriptData(
            primary_language="English",
            secondary_languages=[],
            speaker_identification_feasible=False,
            timestamps_preserved=True,
            segments=[
                TranscriptSegment(
                    speaker=SpeakerRole.UNKNOWN,
                    speaker_confidence_note=None,
                    start_timestamp="00:02",
                    end_timestamp="00:08",
                    text="Good morning! How has overall counter business been this week?",
                ),
                TranscriptSegment(
                    speaker=SpeakerRole.UNKNOWN,
                    speaker_confidence_note=None,
                    start_timestamp="00:09",
                    end_timestamp="00:18",
                    text="Demand for syrup packs is up, but we are out of stock on the 100ml bottle.",
                ),
            ],
            full_transcript=(
                "[00:02] Good morning! How has overall counter business been this week?\n"
                "[00:09] Demand for syrup packs is up, but we are out of stock on the 100ml bottle."
            ),
            transcription_notes="Transcribed locally via Whisper (base).",
            audio_filename=audio.filename,
            audio_format=audio.audio_format,
        )


class FakeAIAnalysisService(AIAnalysisService):
    def analyze_conversation(
        self,
        transcript: TranscriptData,
        checklist_activities: List[Dict[str, Any]],
    ) -> GeminiConversationAnalysisResponse:
        intelligence = ConversationIntelligenceData(
            questions_asked=[
                QuestionAnswerPair(
                    question="How has overall counter business been this week?",
                    timestamp="00:02",
                    retailer_response="Demand for syrup packs is up, out of stock on 100ml bottle.",
                    information_type=InformationType.EXPLICITLY_STATED,
                )
            ],
            retailer_responses=[
                InsightItem(
                    summary="Retailer reported increased demand for syrup packs and stockout on 100ml bottle.",
                    information_type=InformationType.EXPLICITLY_STATED,
                    evidence="[00:09] we are out of stock on the 100ml bottle.",
                )
            ],
            business_performance=[
                InsightItem(
                    summary="Store counter demand is rising this week.",
                    information_type=InformationType.EXPLICITLY_STATED,
                    evidence="[00:09] Demand for syrup packs is up",
                )
            ],
            current_demand=[
                InsightItem(
                    summary="High customer demand for syrup packs.",
                    information_type=InformationType.EXPLICITLY_STATED,
                    evidence="[00:09] Demand for syrup packs is up",
                )
            ],
            stock_availability=[
                InsightItem(
                    summary="100ml bottle is currently out of stock.",
                    information_type=InformationType.EXPLICITLY_STATED,
                    evidence="[00:09] out of stock on the 100ml bottle.",
                )
            ],
            product_requirements=[
                InsightItem(
                    summary="Likely needs immediate replenishment of 100ml syrup packs.",
                    information_type=InformationType.INFERRED,
                    evidence="[00:09] out of stock on the 100ml bottle.",
                    confidence_note="Inferred from reported stockout combined with rising demand.",
                )
            ],
            order_replenishment_opportunities=[
                InsightItem(
                    summary="Clear replenishment opportunity for 100ml syrup SKUs.",
                    information_type=InformationType.INFERRED,
                    evidence="[00:09] Demand for syrup packs is up, but we are out of stock on the 100ml bottle.",
                    confidence_note="Rep did not close an order despite stockout cue.",
                )
            ],
        )

        # 4 covered, 1 incomplete, 5 missed => (4 + 0.5) / 10 * 100 = 45.0%
        status_map = {
            "business_performance": (ChecklistStatus.COVERED_AND_ANSWERED, "[00:02] Rep asked about counter business."),
            "current_demand": (ChecklistStatus.COVERED_AND_ANSWERED, "[00:09] Demand for syrup packs is up."),
            "stock_availability": (ChecklistStatus.COVERED_AND_ANSWERED, "[00:09] Out of stock on the 100ml bottle."),
            "product_requirements": (ChecklistStatus.COVERED_AND_ANSWERED, "[00:09] 100ml bottle requirement surfaced."),
            "order_replenishment_opportunities": (ChecklistStatus.DISCUSSED_BUT_INCOMPLETE, "[00:09] Stockout surfaced without closing an order."),
            "competitor_activity": (ChecklistStatus.MISSED, None),
            "pricing_concerns": (ChecklistStatus.MISSED, None),
            "promotional_schemes": (ChecklistStatus.MISSED, None),
            "product_movement": (ChecklistStatus.MISSED, None),
            "objections": (ChecklistStatus.MISSED, None),
        }
        assessments = [
            GeminiChecklistAssessment(
                activity_id=act["id"],
                status=status_map[act["id"]][0],
                evidence=status_map[act["id"]][1],
                rationale=f"Assessment for {act['id']}",
            )
            for act in checklist_activities
        ]
        return GeminiConversationAnalysisResponse(
            speaker_attributions=[
                SegmentSpeakerAttribution(
                    segment_index=0,
                    speaker=SpeakerRole.REPRESENTATIVE,
                    speaker_confidence_note="Rep greeting and asking about counter business",
                ),
                SegmentSpeakerAttribution(
                    segment_index=1,
                    speaker=SpeakerRole.RETAILER,
                    speaker_confidence_note="Retailer reporting demand and stockout",
                ),
            ],
            conversation_intelligence=intelligence,
            checklist_assessments=assessments,
        )


class FakeCoachingService:
    def generate_coaching(
        self,
        *,
        transcript: TranscriptData,
        intelligence: ConversationIntelligenceData,
        checklist: ChecklistEvaluationData,
        visit_id: str | None = None,
    ) -> CoachingData:
        recs = [
            CoachingRecommendation(
                recommendation_id="rec-1-test",
                priority=CoachingPriority.HIGH,
                activity_id="order_replenishment_opportunities",
                identified_gap="Failed to convert stockout into a replenishment order.",
                evidence="[00:09] out of stock on the 100ml bottle.",
                recommended_action="Immediately propose a restock quantity whenever a retailer reports a stockout.",
                reason="Prevents lost shelf sales to competitors.",
                suggested_question="Since the 100ml bottle is out of stock, should I book 2 dozen units for tomorrow's dispatch?",
                implementation_status=ImplementationStatus.PENDING,
                is_simulated=False,
            ),
            CoachingRecommendation(
                recommendation_id="rec-2-test",
                priority=CoachingPriority.MEDIUM,
                activity_id="promotional_schemes",
                identified_gap="Promotional schemes were not discussed.",
                evidence="No discussion observed in transcript for 'Promotional schemes'.",
                recommended_action="Present active trade bonus slabs before wrapping up the call.",
                reason="Increases order size per visit.",
                suggested_question="Have you seen our 10+1 promotional scheme running on syrup packs this month?",
                implementation_status=ImplementationStatus.PENDING,
                is_simulated=False,
            ),
        ]
        return CoachingData(
            visit_id=visit_id,
            coaching_summary="Strong discovery on demand and stockout, but missed closing the replenishment order and sharing schemes.",
            total_recommendations=2,
            high_priority_count=1,
            medium_priority_count=1,
            low_priority_count=0,
            recommendations=recs,
        )


def _override_ai_services(client: TestClient) -> None:
    app = client.app  # type: ignore[attr-defined]
    app.dependency_overrides[get_transcription_service] = lambda: FakeTranscriptionService()
    app.dependency_overrides[get_ai_analysis_service] = lambda: FakeAIAnalysisService()
    app.dependency_overrides[get_coaching_service] = lambda: FakeCoachingService()


def test_full_visit_analysis_and_retrieval_flow(client: TestClient) -> None:
    _override_ai_services(client)

    wav_bytes = make_valid_wav_bytes()
    post_resp = client.post(
        "/api/visits/analyze",
        data={
            "representative_name": "Karan Mehta",
            "retailer_name": "Sunrise Pharmacy",
            "retailer_type": "Retail Pharmacy",
            "visit_date": "2026-12-12",
        },
        files={"audio": ("sunrise_visit.wav", wav_bytes, "audio/wav")},
    )

    assert post_resp.status_code == 201
    body = post_resp.json()
    validated_envelope = APIResponse[VisitAnalysisData].model_validate(body)
    assert validated_envelope.success is True

    data = body["data"]
    visit_id = data["visit"]["visit_id"]
    assert data["visit"]["representative_name"] == "Karan Mehta"
    assert data["visit"]["audio_format"] == "wav"
    assert data["performance_metrics"] is not None
    assert data["performance_metrics"]["total_processing_time_seconds"] >= 0.0
    assert data["performance_metrics"]["stt_model_name"]
    assert data["performance_metrics"]["llm_model_name"]
    assert data["checklist"]["summary"]["visit_score"] == 45.0
    assert data["checklist"]["summary"]["earned_points"] == 4.5
    assert data["checklist"]["summary"]["applicable_points"] == 10.0
    assert len(data["checklist"]["items"]) == len(ChecklistService().activities)
    assert data["coaching"]["high_priority_count"] == 1

    # Verify individual GET endpoints read cleanly from SQLite
    visit_resp = client.get(f"/api/visits/{visit_id}")
    assert visit_resp.status_code == 200
    assert visit_resp.json()["data"]["visit"]["visit_id"] == visit_id

    transcript_resp = client.get(f"/api/visits/{visit_id}/transcript")
    assert transcript_resp.status_code == 200
    t_data = transcript_resp.json()["data"]
    assert t_data["primary_language"] == "English"
    assert t_data["speaker_identification_feasible"] is True
    assert t_data["segments"][0]["speaker"] == "representative"
    assert t_data["segments"][1]["speaker"] == "retailer"

    checklist_resp = client.get(f"/api/visits/{visit_id}/checklist")
    assert checklist_resp.status_code == 200
    assert checklist_resp.json()["data"]["summary"]["visit_score"] == 45.0

    coaching_resp = client.get(f"/api/visits/{visit_id}/coaching")
    assert coaching_resp.status_code == 200
    assert coaching_resp.json()["data"]["total_recommendations"] == 2

    # Supervisor dashboard live-only check
    dash_live = client.get("/api/supervisor/dashboard?include_simulated=false")
    assert dash_live.status_code == 200
    dash_data = dash_live.json()["data"]
    assert dash_data["live_visit_count"] == 1
    assert dash_data["simulated_visit_count"] == 0
    assert dash_data["representatives"][0]["representative_name"] == "Karan Mehta"
    assert dash_data["representatives"][0]["average_visit_score"] == 45.0

    # Supervisor dashboard with simulated POC data clearly labeled
    dash_with_sim = client.get("/api/supervisor/dashboard?include_simulated=true")
    assert dash_with_sim.status_code == 200
    validated_dash = APIResponse[SupervisorDashboardData].model_validate(dash_with_sim.json())
    sim_data = validated_dash.data
    assert sim_data.live_visit_count == 1
    assert sim_data.simulated_visit_count > 0
    assert sim_data.simulation_notice is not None
    sim_reps = [r for r in sim_data.representatives if r.contains_simulated_data]
    assert len(sim_reps) >= 1
    assert all(pt.is_simulated for rep in sim_reps for pt in rep.visit_scores)


def test_placeholder_and_missing_metadata_sanitized_to_null_or_default(
    client: TestClient,
) -> None:
    _override_ai_services(client)

    wav_bytes = make_valid_wav_bytes()
    resp = client.post(
        "/api/visits/analyze",
        data={
            "representative_name": "string",
            "retailer_name": "string",
            "retailer_type": "string",
            "visit_date": "string",
        },
        files={"audio": ("swagger_test.wav", wav_bytes, "audio/wav")},
    )
    assert resp.status_code == 201
    visit_meta = resp.json()["data"]["visit"]
    assert visit_meta["representative_name"] == "Field Representative"
    assert visit_meta["retailer_name"] is None
    assert visit_meta["retailer_type"] is None
    assert visit_meta["visit_date"] == date.today().isoformat()


def test_missing_optional_metadata_uses_null_and_invalid_date_returns_422(
    client: TestClient,
) -> None:
    _override_ai_services(client)

    wav_bytes = make_valid_wav_bytes()
    resp_missing = client.post(
        "/api/visits/analyze",
        files={"audio": ("minimal.wav", wav_bytes, "audio/wav")},
    )
    assert resp_missing.status_code == 201
    visit_meta = resp_missing.json()["data"]["visit"]
    assert visit_meta["representative_name"] == "Field Representative"
    assert visit_meta["retailer_name"] is None
    assert visit_meta["retailer_type"] is None
    assert visit_meta["visit_date"] == date.today().isoformat()

    resp_bad_date = client.post(
        "/api/visits/analyze",
        data={"visit_date": "not-a-valid-date"},
        files={"audio": ("bad_date.wav", wav_bytes, "audio/wav")},
    )
    assert resp_bad_date.status_code == 422
    assert resp_bad_date.json()["error"]["code"] == "INVALID_VISIT_DATE"


def test_m4a_upload_works_end_to_end(client: TestClient) -> None:
    _override_ai_services(client)

    m4a_bytes = make_valid_m4a_bytes()
    post_resp = client.post(
        "/api/visits/analyze",
        data={"representative_name": "Neha Verma"},
        files={"audio": ("store_call.m4a", m4a_bytes, "audio/m4a")},
    )
    assert post_resp.status_code == 201
    assert post_resp.json()["data"]["visit"]["audio_format"] == "m4a"


def test_get_nonexistent_visit_returns_404(client: TestClient) -> None:
    resp = client.get("/api/visits/does-not-exist-123")
    assert resp.status_code == 404
    body = resp.json()
    assert body["success"] is False
    assert body["error"]["code"] == "NOT_FOUND"


def test_list_visits_for_recent_visits_feed(client: TestClient) -> None:
    _override_ai_services(client)

    empty_resp = client.get("/api/visits")
    assert empty_resp.status_code == 200
    empty_data = APIResponse[VisitListData].model_validate(empty_resp.json()).data
    assert empty_data.total_count == 0
    assert empty_data.visits == []

    wav_bytes = make_valid_wav_bytes()
    first = client.post(
        "/api/visits/analyze",
        data={"representative_name": "Karan Mehta", "retailer_name": "Sunrise Pharmacy"},
        files={"audio": ("call_1.wav", wav_bytes, "audio/wav")},
    )
    second = client.post(
        "/api/visits/analyze",
        data={"representative_name": "Neha Verma", "retailer_name": "City Chemist"},
        files={"audio": ("call_2.wav", wav_bytes, "audio/wav")},
    )
    assert first.status_code == 201
    assert second.status_code == 201
    second_id = second.json()["data"]["visit"]["visit_id"]

    list_resp = client.get("/api/visits?limit=10&offset=0")
    assert list_resp.status_code == 200
    list_data = APIResponse[VisitListData].model_validate(list_resp.json()).data
    assert list_data.total_count == 2
    assert len(list_data.visits) == 2
    # Newest visit appears first
    assert list_data.visits[0].visit_id == second_id
    assert list_data.visits[0].representative_name == "Neha Verma"
    assert list_data.visits[0].visit_score == 45.0
    assert list_data.visits[0].total_recommendations == 2

    filtered_resp = client.get("/api/visits?representative_name=karan")
    assert filtered_resp.status_code == 200
    filtered_data = APIResponse[VisitListData].model_validate(filtered_resp.json()).data
    assert filtered_data.total_count == 1
    assert filtered_data.visits[0].representative_name == "Karan Mehta"
