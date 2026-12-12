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

                # Deterministic evidence guardrail: supported classifications require evidence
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

        results: List[ChecklistItemResult] = []
        gaps: List[ChecklistItemResult] = []

        earned_points = 0.0
        applicable_points = 0.0
        covered_count = 0
        incomplete_count = 0
        missed_count = 0
        not_applicable_count = 0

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

        summary = ChecklistScoringSummary(
            visit_score=visit_score,
            earned_points=round(earned_points, 2),
            applicable_points=round(applicable_points, 2),
            total_activities=len(results),
            covered_count=covered_count,
            incomplete_count=incomplete_count,
            missed_count=missed_count,
            not_applicable_count=not_applicable_count,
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
