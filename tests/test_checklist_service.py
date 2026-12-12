"""Independent unit tests for deterministic sales checklist scoring and evidence auditing."""

from app.models.schemas import (
    ChecklistStatus,
    GeminiChecklistAssessment,
    InternalChecklistSubstatus,
)
from app.services.checklist_service import ChecklistService


def _build_assessments(
    status_overrides: dict[str, tuple[ChecklistStatus, str | None]],
    substatus_overrides: dict[str, InternalChecklistSubstatus] | None = None,
) -> list[GeminiChecklistAssessment]:
    service = ChecklistService()
    substatus_overrides = substatus_overrides or {}
    assessments = []
    for act in service.activities:
        act_id = act["id"]
        status, evidence = status_overrides.get(
            act_id,
            (ChecklistStatus.COVERED_AND_ANSWERED, f"Distinct evidence for {act_id}"),
        )
        assessments.append(
            GeminiChecklistAssessment(
                activity_id=act_id,
                status=status,
                internal_substatus=substatus_overrides.get(act_id),
                evidence=evidence,
                rationale=f"Rationale for {act_id}",
            )
        )
    return assessments


def test_checklist_loads_10_activities() -> None:
    service = ChecklistService()
    assert len(service.activities) == 10
    expected_ids = {
        "business_performance",
        "current_demand",
        "stock_availability",
        "competitor_activity",
        "pricing_concerns",
        "product_requirements",
        "promotional_schemes",
        "product_movement",
        "objections",
        "order_replenishment_opportunities",
    }
    assert {a["id"] for a in service.activities} == expected_ids


def test_all_covered_scores_100() -> None:
    service = ChecklistService()
    assessments = _build_assessments({})
    result = service.evaluate(assessments, visit_id="v-100")

    assert result.summary.visit_score == 100.0
    assert result.summary.earned_points == 10.0
    assert result.summary.applicable_points == 10.0
    assert result.summary.covered_count == 10
    assert result.summary.missed_count == 0
    assert result.gaps == []


def test_all_four_statuses_and_internal_substatus_separation() -> None:
    """
    Policy check:
    - 5 COVERED_AND_ANSWERED = 5.0 points (5 applicable)
    - 2 DISCUSSED_BUT_INCOMPLETE = 1.0 point (2 applicable)
    - 1 MISSED = 0.0 points (1 applicable)
    - 2 NOT_APPLICABLE_OR_INSUFFICIENT_EVIDENCE = excluded from denominator
      (1 internally NOT_APPLICABLE, 1 internally INSUFFICIENT_EVIDENCE)
    Earned = 6.0, Applicable = 8.0 => Score = 75.0%
    """
    service = ChecklistService()
    assessments = _build_assessments(
        {
            "competitor_activity": (
                ChecklistStatus.DISCUSSED_BUT_INCOMPLETE,
                "[01:12] Rep mentioned competitor briefly.",
            ),
            "pricing_concerns": (
                ChecklistStatus.DISCUSSED_BUT_INCOMPLETE,
                "[02:05] Margin asked without follow-up.",
            ),
            "promotional_schemes": (ChecklistStatus.MISSED, "Should be forced to null"),
            "objections": (ChecklistStatus.NOT_APPLICABLE_OR_INSUFFICIENT_EVIDENCE, None),
            "product_movement": (ChecklistStatus.NOT_APPLICABLE_OR_INSUFFICIENT_EVIDENCE, "N/A"),
        },
        substatus_overrides={
            "objections": InternalChecklistSubstatus.NOT_APPLICABLE,
            "product_movement": InternalChecklistSubstatus.INSUFFICIENT_EVIDENCE,
        },
    )

    result = service.evaluate(assessments, visit_id="v-mixed")
    assert result.summary.earned_points == 6.0
    assert result.summary.applicable_points == 8.0
    assert result.summary.visit_score == 75.0
    assert result.summary.covered_count == 5
    assert result.summary.incomplete_count == 2
    assert result.summary.missed_count == 1
    assert result.summary.not_applicable_count == 2

    by_id = {item.activity_id: item for item in result.items}
    assert by_id["promotional_schemes"].evidence is None
    assert by_id["objections"].status == ChecklistStatus.NOT_APPLICABLE_OR_INSUFFICIENT_EVIDENCE
    assert by_id["objections"].internal_substatus == InternalChecklistSubstatus.NOT_APPLICABLE
    assert by_id["product_movement"].status == ChecklistStatus.NOT_APPLICABLE_OR_INSUFFICIENT_EVIDENCE
    assert by_id["product_movement"].internal_substatus == InternalChecklistSubstatus.INSUFFICIENT_EVIDENCE
    assert by_id["product_movement"].evidence is None
    assert by_id["product_movement"].points_earned is None
    assert by_id["product_movement"].max_applicable_points == 0.0
    assert len(result.gaps) == 3


def test_missing_evidence_downgrades_claimed_covered_item() -> None:
    """A supported classification without transcript evidence must be downgraded safely."""
    service = ChecklistService()
    assessments = _build_assessments(
        {
            "pricing_concerns": (ChecklistStatus.COVERED_AND_ANSWERED, None),
            "competitor_activity": (ChecklistStatus.DISCUSSED_BUT_INCOMPLETE, "   "),
        }
    )

    result = service.evaluate(assessments, visit_id="v-missing-ev")
    by_id = {item.activity_id: item for item in result.items}

    assert by_id["pricing_concerns"].status == ChecklistStatus.NOT_APPLICABLE_OR_INSUFFICIENT_EVIDENCE
    assert by_id["pricing_concerns"].internal_substatus == InternalChecklistSubstatus.INSUFFICIENT_EVIDENCE
    assert by_id["pricing_concerns"].evidence_audit_note is not None
    assert by_id["competitor_activity"].status == ChecklistStatus.NOT_APPLICABLE_OR_INSUFFICIENT_EVIDENCE
    assert result.summary.applicable_points == 8.0
    assert result.summary.visit_score == 100.0


def test_duplicate_evidence_across_activities_is_audited() -> None:
    service = ChecklistService()
    shared_quote = "[01:05] How many pieces will you sell in a month? / [01:10] Around 120 pieces."
    assessments = _build_assessments(
        {
            "current_demand": (ChecklistStatus.COVERED_AND_ANSWERED, shared_quote),
            "product_movement": (ChecklistStatus.COVERED_AND_ANSWERED, shared_quote),
        }
    )

    result = service.evaluate(assessments)
    by_id = {item.activity_id: item for item in result.items}

    assert "Product movement" in (by_id["current_demand"].evidence_audit_note or "")
    assert "Current demand" in (by_id["product_movement"].evidence_audit_note or "")


def test_all_not_applicable_returns_zero_without_division_error() -> None:
    service = ChecklistService()
    assessments = [
        GeminiChecklistAssessment(
            activity_id=act["id"],
            status=ChecklistStatus.NOT_APPLICABLE_OR_INSUFFICIENT_EVIDENCE,
            internal_substatus=InternalChecklistSubstatus.INSUFFICIENT_EVIDENCE,
            evidence=None,
            rationale="Audio was blank.",
        )
        for act in service.activities
    ]

    result = service.evaluate(assessments)
    assert result.summary.applicable_points == 0.0
    assert result.summary.earned_points == 0.0
    assert result.summary.visit_score == 0.0
    assert result.summary.not_applicable_count == 10
