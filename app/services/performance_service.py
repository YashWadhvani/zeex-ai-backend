"""SQLite visit persistence and supervisor performance intelligence service."""

import json
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.exceptions import ResourceNotFoundError
from app.models.entities import CoachingImplementationRecord, VisitRecord
from app.models.schemas import (
    ChecklistEvaluationData,
    ChecklistStatus,
    CoachingData,
    CoachingPriority,
    ConversationIntelligenceData,
    ImplementationStatus,
    ImplementationStatusBreakdown,
    PerformanceMetricsData,
    RepeatedMissedActivity,
    RepPerformanceSummary,
    SupervisorCoachingItem,
    SupervisorDashboardData,
    TranscriptData,
    VisitAnalysisData,
    VisitListData,
    VisitListItem,
    VisitMetadata,
    VisitScorePoint,
)
from app.services.audio_service import ValidatedAudio


def _build_simulated_poc_records() -> Tuple[List[dict], List[dict]]:
    """Return clearly labeled simulated POC records for supervisor dashboard demonstration."""
    simulated_visits = [
        {
            "visit_id": "sim-visit-001",
            "representative_name": "Aarav Sharma (Simulated POC)",
            "retailer_name": "MedPlus Care Pharmacy (Simulated)",
            "visit_date": "2026-12-08",
            "visit_score": 65.0,
            "missed_activities": [
                ("competitor_activity", "Competitor activity"),
                ("promotional_schemes", "Promotional schemes"),
                ("objections", "Objections"),
            ],
            "incomplete_activities": [
                ("pricing_concerns", "Pricing concerns"),
            ],
            "is_simulated": True,
        },
        {
            "visit_id": "sim-visit-002",
            "representative_name": "Aarav Sharma (Simulated POC)",
            "retailer_name": "Apollo Wellness Chemist (Simulated)",
            "visit_date": "2026-12-10",
            "visit_score": 75.0,
            "missed_activities": [
                ("competitor_activity", "Competitor activity"),
                ("promotional_schemes", "Promotional schemes"),
            ],
            "incomplete_activities": [
                ("order_replenishment_opportunities", "Order/replenishment opportunities"),
            ],
            "is_simulated": True,
        },
        {
            "visit_id": "sim-visit-003",
            "representative_name": "Priya Nair (Simulated POC)",
            "retailer_name": "City Health Mart (Simulated)",
            "visit_date": "2026-12-09",
            "visit_score": 80.0,
            "missed_activities": [
                ("product_movement", "Product movement"),
            ],
            "incomplete_activities": [
                ("competitor_activity", "Competitor activity"),
                ("pricing_concerns", "Pricing concerns"),
            ],
            "is_simulated": True,
        },
    ]

    simulated_coaching = [
        SupervisorCoachingItem(
            recommendation_id="sim-rec-001",
            visit_id="sim-visit-001",
            representative_name="Aarav Sharma (Simulated POC)",
            priority=CoachingPriority.HIGH,
            activity_id="competitor_activity",
            identified_gap="Repeatedly skipped probing competitor brand presence and schemes.",
            recommended_action="Ask about competing brands and wholesale offers before pitching promotions.",
            suggested_question="Which competing brands are currently moving fastest on your counter, and what trade margins are they offering?",
            implementation_status=ImplementationStatus.IN_PROGRESS,
            notes="Simulated POC follow-up: Rep acknowledged feedback during weekly huddle.",
            is_simulated=True,
        ),
        SupervisorCoachingItem(
            recommendation_id="sim-rec-002",
            visit_id="sim-visit-002",
            representative_name="Aarav Sharma (Simulated POC)",
            priority=CoachingPriority.HIGH,
            activity_id="promotional_schemes",
            identified_gap="Did not communicate active December bonus-goods slab.",
            recommended_action="Review active promotional scheme card at the start of every call.",
            suggested_question="Would you like to lock in our 10+1 bonus scheme on fast-moving SKUs before Friday?",
            implementation_status=ImplementationStatus.PENDING,
            notes="Simulated POC follow-up: Scheduled for next store visit.",
            is_simulated=True,
        ),
        SupervisorCoachingItem(
            recommendation_id="sim-rec-003",
            visit_id="sim-visit-003",
            representative_name="Priya Nair (Simulated POC)",
            priority=CoachingPriority.MEDIUM,
            activity_id="product_movement",
            identified_gap="Checked stock availability without verifying sell-through speed or near-expiry packs.",
            recommended_action="Check shelf movement velocity and near-expiry rotation on every visit.",
            suggested_question="Which pack sizes are turning over weekly versus sitting on the shelf for more than 30 days?",
            implementation_status=ImplementationStatus.IMPLEMENTED,
            notes="Simulated POC follow-up: Verified implemented in subsequent coaching check-in.",
            is_simulated=True,
        ),
    ]

    return simulated_visits, simulated_coaching


class PerformanceService:
    """Manages SQLite visit persistence and aggregates supervisor intelligence."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()

    def save_visit_analysis(
        self,
        db: Session,
        *,
        visit_id: str,
        representative_name: str,
        retailer_name: Optional[str],
        retailer_type: Optional[str],
        visit_date: str,
        audio: ValidatedAudio,
        transcript: TranscriptData,
        intelligence: ConversationIntelligenceData,
        checklist: ChecklistEvaluationData,
        coaching: CoachingData,
        performance_metrics: Optional[PerformanceMetricsData] = None,
    ) -> VisitAnalysisData:
        """Persist analyzed visit and its coaching recommendations into SQLite."""
        transcript_with_id = transcript.model_copy(update={"visit_id": visit_id})
        checklist_with_id = checklist.model_copy(update={"visit_id": visit_id})
        coaching_with_id = coaching.model_copy(update={"visit_id": visit_id})

        visit_record = VisitRecord(
            id=visit_id,
            representative_name=representative_name,
            retailer_name=retailer_name,
            retailer_type=retailer_type,
            visit_date=visit_date,
            audio_filename=audio.filename,
            audio_format=audio.audio_format,
            audio_size_bytes=audio.size_bytes,
            detected_language=transcript.primary_language,
            transcript_json=transcript_with_id.model_dump_json(),
            intelligence_json=intelligence.model_dump_json(),
            checklist_json=checklist_with_id.model_dump_json(),
            coaching_json=coaching_with_id.model_dump_json(),
            performance_metrics_json=(
                performance_metrics.model_dump_json()
                if performance_metrics is not None
                else None
            ),
            visit_score=checklist.summary.visit_score,
            earned_points=checklist.summary.earned_points,
            applicable_points=checklist.summary.applicable_points,
            is_simulated=False,
        )
        db.add(visit_record)

        for rec in coaching_with_id.recommendations:
            impl_record = CoachingImplementationRecord(
                id=uuid.uuid4().hex,
                visit_id=visit_id,
                recommendation_id=rec.recommendation_id,
                representative_name=representative_name,
                activity_id=rec.activity_id,
                priority=rec.priority.value,
                identified_gap=rec.identified_gap,
                recommended_action=rec.recommended_action,
                implementation_status=rec.implementation_status.value,
                notes=None,
                is_simulated=False,
            )
            db.add(impl_record)

        db.commit()
        db.refresh(visit_record)

        return self._record_to_visit_analysis(visit_record)

    def list_visits(
        self,
        db: Session,
        *,
        limit: int = 20,
        offset: int = 0,
        representative_name: Optional[str] = None,
    ) -> VisitListData:
        """Return paginated visit summaries ordered newest-first for recent visits UI."""
        base_stmt = select(VisitRecord)
        count_stmt = select(func.count()).select_from(VisitRecord)

        if representative_name and representative_name.strip():
            pattern = f"%{representative_name.strip()}%"
            base_stmt = base_stmt.where(VisitRecord.representative_name.ilike(pattern))
            count_stmt = count_stmt.where(VisitRecord.representative_name.ilike(pattern))

        total_count = int(db.scalar(count_stmt) or 0)
        records = db.scalars(
            base_stmt.order_by(VisitRecord.created_at.desc())
            .offset(offset)
            .limit(limit)
        ).all()

        items: List[VisitListItem] = []
        for record in records:
            transcript = TranscriptData.model_validate_json(record.transcript_json)
            checklist = ChecklistEvaluationData.model_validate_json(record.checklist_json)
            coaching = CoachingData.model_validate_json(record.coaching_json)

            items.append(
                VisitListItem(
                    visit_id=record.id,
                    representative_name=record.representative_name,
                    retailer_name=record.retailer_name,
                    retailer_type=record.retailer_type,
                    visit_date=record.visit_date,
                    audio_filename=record.audio_filename,
                    audio_format=record.audio_format,
                    audio_duration_seconds=transcript.audio_duration_seconds,
                    detected_language=record.detected_language,
                    visit_score=record.visit_score,
                    earned_points=record.earned_points,
                    applicable_points=record.applicable_points,
                    covered_count=checklist.summary.covered_count,
                    incomplete_count=checklist.summary.incomplete_count,
                    missed_count=checklist.summary.missed_count,
                    not_applicable_count=checklist.summary.not_applicable_count,
                    total_recommendations=coaching.total_recommendations,
                    high_priority_count=coaching.high_priority_count,
                    needs_human_review=transcript.needs_human_review,
                    is_simulated=record.is_simulated,
                    created_at=record.created_at,
                )
            )

        return VisitListData(
            total_count=total_count,
            limit=limit,
            offset=offset,
            visits=items,
        )

    def get_visit_analysis(self, db: Session, visit_id: str) -> VisitAnalysisData:
        record = self._get_visit_or_404(db, visit_id)
        return self._record_to_visit_analysis(record)

    def get_visit_transcript(self, db: Session, visit_id: str) -> TranscriptData:
        record = self._get_visit_or_404(db, visit_id)
        return TranscriptData.model_validate_json(record.transcript_json)

    def get_visit_checklist(self, db: Session, visit_id: str) -> ChecklistEvaluationData:
        record = self._get_visit_or_404(db, visit_id)
        return ChecklistEvaluationData.model_validate_json(record.checklist_json)

    def get_visit_coaching(self, db: Session, visit_id: str) -> CoachingData:
        record = self._get_visit_or_404(db, visit_id)
        coaching = CoachingData.model_validate_json(record.coaching_json)

        impl_rows = db.scalars(
            select(CoachingImplementationRecord).where(
                CoachingImplementationRecord.visit_id == visit_id
            )
        ).all()
        status_map = {
            row.recommendation_id: ImplementationStatus(row.implementation_status)
            for row in impl_rows
        }
        updated_recs = [
            rec.model_copy(
                update={
                    "implementation_status": status_map.get(
                        rec.recommendation_id,
                        rec.implementation_status,
                    )
                }
            )
            for rec in coaching.recommendations
        ]
        return coaching.model_copy(update={"recommendations": updated_recs})

    def get_supervisor_dashboard(
        self,
        db: Session,
        *,
        include_simulated: bool = True,
    ) -> SupervisorDashboardData:
        """Aggregate representative scores, repeated missed checklist items, and coaching tracking."""
        visit_records = db.scalars(
            select(VisitRecord).order_by(VisitRecord.created_at.asc())
        ).all()
        impl_records = db.scalars(
            select(CoachingImplementationRecord).order_by(
                CoachingImplementationRecord.updated_at.desc()
            )
        ).all()

        # Track per-rep and global metrics
        rep_visits: Dict[str, List[VisitScorePoint]] = defaultdict(list)
        rep_coaching: Dict[str, List[SupervisorCoachingItem]] = defaultdict(list)
        rep_gap_counts: Dict[str, Dict[str, dict]] = defaultdict(dict)
        global_gap_counts: Dict[str, dict] = {}
        global_impl_counts = {
            ImplementationStatus.PENDING: 0,
            ImplementationStatus.IN_PROGRESS: 0,
            ImplementationStatus.IMPLEMENTED: 0,
            ImplementationStatus.DISMISSED: 0,
        }

        live_visit_count = 0
        simulated_visit_count = 0

        # Index coaching metadata by (visit_id, recommendation_id) for suggested_question lookup
        visit_coaching_lookup: Dict[str, Dict[str, str]] = {}
        for visit in visit_records:
            checklist = ChecklistEvaluationData.model_validate_json(visit.checklist_json)
            coaching = CoachingData.model_validate_json(visit.coaching_json)
            visit_coaching_lookup[visit.id] = {
                rec.recommendation_id: rec.suggested_question
                for rec in coaching.recommendations
            }

            missed_names = [
                item.name
                for item in checklist.items
                if item.status == ChecklistStatus.MISSED
            ]

            rep_visits[visit.representative_name].append(
                VisitScorePoint(
                    visit_id=visit.id,
                    visit_date=visit.visit_date,
                    retailer_name=visit.retailer_name,
                    visit_score=visit.visit_score,
                    missed_activities=missed_names,
                    is_simulated=visit.is_simulated,
                )
            )

            if visit.is_simulated:
                simulated_visit_count += 1
            else:
                live_visit_count += 1

            for item in checklist.items:
                if item.status in (
                    ChecklistStatus.MISSED,
                    ChecklistStatus.DISCUSSED_BUT_INCOMPLETE,
                ):
                    self._accumulate_gap(
                        rep_gap_counts[visit.representative_name],
                        activity_id=item.activity_id,
                        activity_name=item.name,
                        status=item.status,
                        rep_name=visit.representative_name,
                    )
                    self._accumulate_gap(
                        global_gap_counts,
                        activity_id=item.activity_id,
                        activity_name=item.name,
                        status=item.status,
                        rep_name=visit.representative_name,
                    )

        for impl in impl_records:
            status = ImplementationStatus(impl.implementation_status)
            global_impl_counts[status] += 1
            suggested_q = visit_coaching_lookup.get(impl.visit_id, {}).get(
                impl.recommendation_id,
                "Could you share an update on this topic during our visit today?",
            )
            rep_coaching[impl.representative_name].append(
                SupervisorCoachingItem(
                    recommendation_id=impl.recommendation_id,
                    visit_id=impl.visit_id,
                    representative_name=impl.representative_name,
                    priority=CoachingPriority(impl.priority),
                    activity_id=impl.activity_id,
                    identified_gap=impl.identified_gap,
                    recommended_action=impl.recommended_action,
                    suggested_question=suggested_q,
                    implementation_status=status,
                    notes=impl.notes,
                    is_simulated=impl.is_simulated,
                )
            )

        simulation_notice: Optional[str] = None
        if include_simulated and self.settings.seed_demo_supervisor_data:
            sim_visits, sim_coaching = _build_simulated_poc_records()
            simulation_notice = (
                "Includes clearly labeled simulated POC records (is_simulated=true) "
                "for supervisor dashboard demonstration alongside any live analyzed visits."
            )
            for sv in sim_visits:
                simulated_visit_count += 1
                rep_name = sv["representative_name"]
                rep_visits[rep_name].append(
                    VisitScorePoint(
                        visit_id=sv["visit_id"],
                        visit_date=sv["visit_date"],
                        retailer_name=sv["retailer_name"],
                        visit_score=sv["visit_score"],
                        missed_activities=[name for _, name in sv["missed_activities"]],
                        is_simulated=True,
                    )
                )
                for act_id, act_name in sv["missed_activities"]:
                    self._accumulate_gap(
                        rep_gap_counts[rep_name],
                        activity_id=act_id,
                        activity_name=act_name,
                        status=ChecklistStatus.MISSED,
                        rep_name=rep_name,
                    )
                    self._accumulate_gap(
                        global_gap_counts,
                        activity_id=act_id,
                        activity_name=act_name,
                        status=ChecklistStatus.MISSED,
                        rep_name=rep_name,
                    )
                for act_id, act_name in sv["incomplete_activities"]:
                    self._accumulate_gap(
                        rep_gap_counts[rep_name],
                        activity_id=act_id,
                        activity_name=act_name,
                        status=ChecklistStatus.DISCUSSED_BUT_INCOMPLETE,
                        rep_name=rep_name,
                    )
                    self._accumulate_gap(
                        global_gap_counts,
                        activity_id=act_id,
                        activity_name=act_name,
                        status=ChecklistStatus.DISCUSSED_BUT_INCOMPLETE,
                        rep_name=rep_name,
                    )

            for sc in sim_coaching:
                global_impl_counts[sc.implementation_status] += 1
                rep_coaching[sc.representative_name].append(sc)

        representatives: List[RepPerformanceSummary] = []
        all_scores: List[float] = []

        for rep_name, score_points in rep_visits.items():
            scores = [pt.visit_score for pt in score_points]
            all_scores.extend(scores)
            live_cnt = sum(1 for pt in score_points if not pt.is_simulated)
            sim_cnt = sum(1 for pt in score_points if pt.is_simulated)

            rep_recs = rep_coaching.get(rep_name, [])
            rep_impl_breakdown = ImplementationStatusBreakdown(
                pending=sum(1 for r in rep_recs if r.implementation_status == ImplementationStatus.PENDING),
                in_progress=sum(1 for r in rep_recs if r.implementation_status == ImplementationStatus.IN_PROGRESS),
                implemented=sum(1 for r in rep_recs if r.implementation_status == ImplementationStatus.IMPLEMENTED),
                dismissed=sum(1 for r in rep_recs if r.implementation_status == ImplementationStatus.DISMISSED),
            )

            representatives.append(
                RepPerformanceSummary(
                    representative_name=rep_name,
                    total_visits=len(score_points),
                    live_visits=live_cnt,
                    simulated_visits=sim_cnt,
                    average_visit_score=round(sum(scores) / len(scores), 2) if scores else 0.0,
                    latest_visit_score=scores[-1] if scores else 0.0,
                    visit_scores=score_points,
                    repeated_missed_activities=self._finalize_gap_list(
                        rep_gap_counts.get(rep_name, {})
                    ),
                    coaching_recommendations=rep_recs,
                    implementation_summary=rep_impl_breakdown,
                    contains_simulated_data=sim_cnt > 0,
                )
            )

        # Show reps with live visits first, then alphabetical
        representatives.sort(key=lambda r: (-r.live_visits, r.representative_name))

        overall_avg = round(sum(all_scores) / len(all_scores), 2) if all_scores else 0.0

        return SupervisorDashboardData(
            generated_at_utc=datetime.now(timezone.utc),
            total_visits=live_visit_count + simulated_visit_count,
            live_visit_count=live_visit_count,
            simulated_visit_count=simulated_visit_count,
            overall_average_score=overall_avg,
            simulation_notice=simulation_notice,
            top_repeated_missed_activities=self._finalize_gap_list(global_gap_counts),
            implementation_overview=ImplementationStatusBreakdown(
                pending=global_impl_counts[ImplementationStatus.PENDING],
                in_progress=global_impl_counts[ImplementationStatus.IN_PROGRESS],
                implemented=global_impl_counts[ImplementationStatus.IMPLEMENTED],
                dismissed=global_impl_counts[ImplementationStatus.DISMISSED],
            ),
            representatives=representatives,
        )

    @staticmethod
    def _accumulate_gap(
        bucket: Dict[str, dict],
        *,
        activity_id: str,
        activity_name: str,
        status: ChecklistStatus,
        rep_name: str,
    ) -> None:
        if activity_id not in bucket:
            bucket[activity_id] = {
                "activity_id": activity_id,
                "activity_name": activity_name,
                "missed_count": 0,
                "incomplete_count": 0,
                "reps": set(),
            }
        entry = bucket[activity_id]
        if status == ChecklistStatus.MISSED:
            entry["missed_count"] += 1
        elif status == ChecklistStatus.DISCUSSED_BUT_INCOMPLETE:
            entry["incomplete_count"] += 1
        entry["reps"].add(rep_name)

    @staticmethod
    def _finalize_gap_list(bucket: Dict[str, dict]) -> List[RepeatedMissedActivity]:
        items = [
            RepeatedMissedActivity(
                activity_id=v["activity_id"],
                activity_name=v["activity_name"],
                missed_count=v["missed_count"],
                incomplete_count=v["incomplete_count"],
                total_gap_occurrences=v["missed_count"] + v["incomplete_count"],
                affected_representatives=sorted(v["reps"]),
            )
            for v in bucket.values()
        ]
        items.sort(key=lambda x: (-x.missed_count, -x.total_gap_occurrences, x.activity_name))
        return items

    @staticmethod
    def _get_visit_or_404(db: Session, visit_id: str) -> VisitRecord:
        record = db.get(VisitRecord, visit_id)
        if record is None:
            raise ResourceNotFoundError(f"Visit '{visit_id}' was not found.")
        return record

    @staticmethod
    def _record_to_visit_analysis(record: VisitRecord) -> VisitAnalysisData:
        metadata = VisitMetadata(
            visit_id=record.id,
            representative_name=record.representative_name,
            retailer_name=record.retailer_name,
            retailer_type=record.retailer_type,
            visit_date=record.visit_date,
            audio_filename=record.audio_filename,
            audio_format=record.audio_format,
            audio_size_bytes=record.audio_size_bytes,
            detected_language=record.detected_language,
            is_simulated=record.is_simulated,
            created_at=record.created_at,
        )
        return VisitAnalysisData(
            visit=metadata,
            transcript=TranscriptData.model_validate_json(record.transcript_json),
            conversation_intelligence=ConversationIntelligenceData.model_validate_json(
                record.intelligence_json
            ),
            checklist=ChecklistEvaluationData.model_validate_json(record.checklist_json),
            coaching=CoachingData.model_validate_json(record.coaching_json),
            performance_metrics=(
                PerformanceMetricsData.model_validate_json(record.performance_metrics_json)
                if record.performance_metrics_json
                else None
            ),
        )
