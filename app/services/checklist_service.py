"""Deterministic sales checklist configuration loader, evidence auditor, and scoring engine."""

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.core.config import get_settings
from app.models.schemas import (
    ChecklistEvaluationData,
    ChecklistItemResult,
    ChecklistScoringSummary,
    ChecklistStatus,
    GeminiChecklistAssessment,
    InternalChecklistSubstatus,
)

STATUS_POINTS: Dict[ChecklistStatus, Optional[float]] = {
    ChecklistStatus.COVERED_AND_ANSWERED: 1.0,
    ChecklistStatus.DISCUSSED_BUT_INCOMPLETE: 0.5,
    ChecklistStatus.MISSED: 0.0,
    ChecklistStatus.NOT_APPLICABLE_OR_INSUFFICIENT_EVIDENCE: None,
}

EMPTY_EVIDENCE_MARKERS = {"", "none", "null", "n/a", "na", "unavailable"}

# Only activities like 'objections' can legitimately be NOT_APPLICABLE when none arose;
# omitted standard sales call activities must be classified as MISSED.
GENUINELY_NOT_APPLICABLE_ACTIVITIES = {"objections"}

SCHEME_QUESTION_ONLY_PATTERN = re.compile(
    r"\b(?:is there|any|do you have|are there)\b.*\b(?:scheme|offer|discount|promo)\b",
    re.IGNORECASE,
)
SCHEME_DETAIL_PATTERN = re.compile(
    r"(?:\b\d+\s*\+\s*\d+\b|\b\d+\s*%|\bbonus\b|\bfree\b|\bslab\b|\btrade discount\b|\boffer on\b|\bscheme on\b|\bwe have\b.*\bscheme\b)",
    re.IGNORECASE,
)
DEMAND_DRIVER_PATTERN = re.compile(
    r"\b(?:patient|customer|prescription|doctor|clinic|season|seasonal|winter|summer|monsoon|footfall|walk-in|demand driver)\b",
    re.IGNORECASE,
)
MOVEMENT_ONLY_PATTERN = re.compile(
    r"\b(?:pieces|boxes|strips|units|month|monthly|week|weekly|fast[- ]moving|slow[- ]moving|sell[- ]through|selling)\b",
    re.IGNORECASE,
)


def _normalize_evidence_key(evidence: str) -> str:
    """Normalize evidence string to detect identical quote reuse across activities."""
    cleaned = re.sub(r"\[\d{1,2}:\d{2}\]", "", evidence.lower())
    cleaned = re.sub(r"[^a-z0-9]+", " ", cleaned).strip()
    return cleaned


class ChecklistService:
    """Deterministic Python business logic for evaluating and scoring the 10-point sales checklist."""

    def __init__(self, checklist_path: Optional[Path] = None) -> None:
        self.checklist_path = checklist_path or get_settings().checklist_path
        self._config = self._load_config()

    def _load_config(self) -> Dict[str, Any]:
        with open(self.checklist_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if "activities" not in data or not isinstance(data["activities"], list):
            raise ValueError("Invalid checklist.json: missing 'activities' list.")
        return data

    @property
    def version(self) -> str:
        return str(self._config.get("version", "1.0.0"))

    @property
    def activities(self) -> List[Dict[str, Any]]:
        return list(self._config["activities"])

    def evaluate(
        self,
        assessments: List[GeminiChecklistAssessment],
        *,
        visit_id: Optional[str] = None,
        transcript_needs_review: bool = False,
    ) -> ChecklistEvaluationData:
        """Compute deterministic checklist scores, audit evidence, and build gap list."""
        assessment_by_id = {item.activity_id: item for item in assessments}

        interim_rows: List[dict] = []
        evidence_usage: Dict[str, List[str]] = defaultdict(list)

        for activity in sorted(self.activities, key=lambda a: a["order"]):
            activity_id = activity["id"]
            activity_name = activity["name"]
            assessment = assessment_by_id.get(activity_id)

            audit_note: Optional[str] = None
            if assessment is None:
                status = ChecklistStatus.NOT_APPLICABLE_OR_INSUFFICIENT_EVIDENCE
                internal_substatus = InternalChecklistSubstatus.INSUFFICIENT_EVIDENCE
                evidence = None
                rationale = "Insufficient evidence available for this checklist activity."
            else:
                status = assessment.status
                internal_substatus = self._resolve_internal_substatus(
                    status=status,
                    raw_substatus=assessment.internal_substatus,
                    rationale=assessment.rationale,
                )
                evidence = self._clean_evidence(assessment.evidence, status)
                rationale = (
                    assessment.rationale.strip()
                    if assessment.rationale and assessment.rationale.strip()
                    else "Evaluated from visit transcript."
                )

                # Rule 1: Do not inflate score by classifying omitted expected activities as NOT_APPLICABLE
                if (
                    status == ChecklistStatus.NOT_APPLICABLE_OR_INSUFFICIENT_EVIDENCE
                    and internal_substatus == InternalChecklistSubstatus.NOT_APPLICABLE
                    and activity_id not in GENUINELY_NOT_APPLICABLE_ACTIVITIES
                ):
                    status = ChecklistStatus.MISSED
                    internal_substatus = InternalChecklistSubstatus.MISSED
                    evidence = None
                    audit_note = (
                        "Reclassified from NOT_APPLICABLE to MISSED: expected sales activity omitted during visit."
                    )
                    rationale = f"{rationale} ({audit_note})"

                # Rule 2: Promotional schemes require an actual communicated scheme, not just asking if one exists
                if (
                    activity_id == "promotional_schemes"
                    and status == ChecklistStatus.COVERED_AND_ANSWERED
                    and evidence is not None
                    and SCHEME_QUESTION_ONLY_PATTERN.search(evidence)
                    and not SCHEME_DETAIL_PATTERN.search(evidence)
                ):
                    status = ChecklistStatus.DISCUSSED_BUT_INCOMPLETE
                    internal_substatus = InternalChecklistSubstatus.DISCUSSED_BUT_INCOMPLETE
                    audit_note = (
                        "Downgraded from COVERED_AND_ANSWERED: asking whether a scheme exists does not communicate an active scheme."
                    )
                    rationale = f"{rationale} ({audit_note})"

                # Rule 3: Supported classifications require transcript evidence
                if (
                    status
                    in (
                        ChecklistStatus.COVERED_AND_ANSWERED,
                        ChecklistStatus.DISCUSSED_BUT_INCOMPLETE,
                    )
                    and evidence is None
                ):
                    status = ChecklistStatus.NOT_APPLICABLE_OR_INSUFFICIENT_EVIDENCE
                    internal_substatus = InternalChecklistSubstatus.INSUFFICIENT_EVIDENCE
                    audit_note = (
                        "Downgraded to insufficient evidence because no supporting transcript quote was provided."
                    )
                    rationale = f"{rationale} ({audit_note})"

            if (
                status
                in (
                    ChecklistStatus.COVERED_AND_ANSWERED,
                    ChecklistStatus.DISCUSSED_BUT_INCOMPLETE,
                )
                and evidence is not None
            ):
                norm_key = _normalize_evidence_key(evidence)
                if norm_key:
                    evidence_usage[norm_key].append(activity_name)

            interim_rows.append(
                {
                    "activity": activity,
                    "status": status,
                    "internal_substatus": internal_substatus,
                    "evidence": evidence,
                    "rationale": rationale,
                    "audit_note": audit_note,
                }
            )

        # Rule 4: Distinguish current_demand (patient/customer/seasonal demand) vs product_movement (monthly sell-through)
        row_by_id = {row["activity"]["id"]: row for row in interim_rows}
        demand_row = row_by_id.get("current_demand")
        movement_row = row_by_id.get("product_movement")
        if (
            demand_row
            and movement_row
            and demand_row["status"] == ChecklistStatus.COVERED_AND_ANSWERED
            and demand_row["evidence"]
            and movement_row["evidence"]
            and _normalize_evidence_key(demand_row["evidence"])
            == _normalize_evidence_key(movement_row["evidence"])
            and MOVEMENT_ONLY_PATTERN.search(demand_row["evidence"])
            and not DEMAND_DRIVER_PATTERN.search(demand_row["evidence"])
        ):
            demand_row["status"] = ChecklistStatus.DISCUSSED_BUT_INCOMPLETE
            demand_row["internal_substatus"] = InternalChecklistSubstatus.DISCUSSED_BUT_INCOMPLETE
            note = (
                "Downgraded from COVERED_AND_ANSWERED: evidence reflects monthly product movement/sell-through without distinct customer/patient/seasonal demand drivers."
            )
            demand_row["audit_note"] = (
                f"{demand_row['audit_note']} {note}".strip()
                if demand_row["audit_note"]
                else note
            )
            demand_row["rationale"] = f"{demand_row['rationale']} ({note})"

        results: List[ChecklistItemResult] = []
        gaps: List[ChecklistItemResult] = []

        earned_points = 0.0
        applicable_points = 0.0
        covered_count = 0
        incomplete_count = 0
        missed_count = 0
        not_applicable_count = 0
        insufficient_evidence_count = 0

        for row in interim_rows:
            activity = row["activity"]
            status: ChecklistStatus = row["status"]
            internal_substatus: InternalChecklistSubstatus = row["internal_substatus"]
            evidence: Optional[str] = row["evidence"]
            rationale: str = row["rationale"]
            audit_note: Optional[str] = row["audit_note"]

            if evidence is not None and status in (
                ChecklistStatus.COVERED_AND_ANSWERED,
                ChecklistStatus.DISCUSSED_BUT_INCOMPLETE,
            ):
                norm_key = _normalize_evidence_key(evidence)
                shared_names = [
                    name for name in evidence_usage.get(norm_key, []) if name != activity["name"]
                ]
                if shared_names:
                    dup_note = (
                        "Shared transcript quote also cited for: "
                        + ", ".join(shared_names)
                        + "."
                    )
                    audit_note = f"{audit_note} {dup_note}".strip() if audit_note else dup_note

            points = STATUS_POINTS[status]
            if points is None:
                max_applicable = 0.0
                not_applicable_count += 1
                if internal_substatus == InternalChecklistSubstatus.INSUFFICIENT_EVIDENCE:
                    insufficient_evidence_count += 1
            else:
                max_applicable = 1.0
                applicable_points += max_applicable
                earned_points += points
                if status == ChecklistStatus.COVERED_AND_ANSWERED:
                    covered_count += 1
                elif status == ChecklistStatus.DISCUSSED_BUT_INCOMPLETE:
                    incomplete_count += 1
                elif status == ChecklistStatus.MISSED:
                    missed_count += 1

            item_result = ChecklistItemResult(
                activity_id=activity["id"],
                order=int(activity["order"]),
                name=activity["name"],
                description=activity["description"],
                status=status,
                internal_substatus=internal_substatus,
                points_earned=points,
                max_applicable_points=max_applicable,
                evidence=evidence,
                rationale=rationale,
                evidence_audit_note=audit_note,
            )
            results.append(item_result)

            if status in (
                ChecklistStatus.MISSED,
                ChecklistStatus.DISCUSSED_BUT_INCOMPLETE,
            ):
                gaps.append(item_result)

        visit_score = (
            round((earned_points / applicable_points) * 100.0, 2)
            if applicable_points > 0.0
            else 0.0
        )

        is_provisional_score = insufficient_evidence_count >= 1
        requires_human_review = is_provisional_score or transcript_needs_review
        score_status_note: Optional[str] = None
        if is_provisional_score:
            score_status_note = (
                f"Provisional score: {insufficient_evidence_count} activity(ies) excluded due to "
                "insufficient evidence; human review required."
            )
        elif transcript_needs_review:
            score_status_note = (
                "Transcript contains uncertain speech or quantities; human review recommended."
            )

        summary = ChecklistScoringSummary(
            visit_score=visit_score,
            earned_points=round(earned_points, 2),
            applicable_points=round(applicable_points, 2),
            total_activities=len(results),
            covered_count=covered_count,
            incomplete_count=incomplete_count,
            missed_count=missed_count,
            not_applicable_count=not_applicable_count,
            insufficient_evidence_count=insufficient_evidence_count,
            is_provisional_score=is_provisional_score,
            requires_human_review=requires_human_review,
            score_status_note=score_status_note,
        )

        return ChecklistEvaluationData(
            visit_id=visit_id,
            checklist_version=self.version,
            summary=summary,
            items=results,
            gaps=gaps,
        )

    @staticmethod
    def _resolve_internal_substatus(
        *,
        status: ChecklistStatus,
        raw_substatus: Optional[InternalChecklistSubstatus],
        rationale: str,
    ) -> InternalChecklistSubstatus:
        if status == ChecklistStatus.COVERED_AND_ANSWERED:
            return InternalChecklistSubstatus.COVERED_AND_ANSWERED
        if status == ChecklistStatus.DISCUSSED_BUT_INCOMPLETE:
            return InternalChecklistSubstatus.DISCUSSED_BUT_INCOMPLETE
        if status == ChecklistStatus.MISSED:
            return InternalChecklistSubstatus.MISSED

        if raw_substatus in (
            InternalChecklistSubstatus.NOT_APPLICABLE,
            InternalChecklistSubstatus.INSUFFICIENT_EVIDENCE,
        ):
            return raw_substatus

        lower_rationale = (rationale or "").lower()
        if any(
            tok in lower_rationale
            for tok in ("insufficient", "inaudible", "uncertain", "cut off", "unclear", "omitted")
        ):
            return InternalChecklistSubstatus.INSUFFICIENT_EVIDENCE
        return InternalChecklistSubstatus.NOT_APPLICABLE

    @staticmethod
    def _clean_evidence(
        raw_evidence: Optional[str],
        status: ChecklistStatus,
    ) -> Optional[str]:
        if status == ChecklistStatus.MISSED:
            return None
        if raw_evidence is None:
            return None
        cleaned = raw_evidence.strip()
        if cleaned.lower() in EMPTY_EVIDENCE_MARKERS:
            return None
        return cleaned
