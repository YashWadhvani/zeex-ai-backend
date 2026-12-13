"""AI coaching recommendation engine grounded in transcript and checklist gaps."""

import re
import uuid
from typing import Any, Dict, List, Optional, Tuple

from app.core.prompts import build_coaching_prompt
from app.models.schemas import (
    ChecklistEvaluationData,
    ChecklistStatus,
    CoachingData,
    CoachingPriority,
    CoachingRecommendation,
    CoachingStrength,
    ConversationIntelligenceData,
    GeminiCoachingRecommendation,
    GeminiCoachingResponse,
    ImplementationStatus,
    TranscriptData,
)
from app.services.gemini_client import GeminiClientWrapper

PRIORITY_ORDER = {
    CoachingPriority.HIGH: 0,
    CoachingPriority.MEDIUM: 1,
    CoachingPriority.LOW: 2,
}

# Patterns indicating specific commercial claims (active schemes, numeric bonus slabs, discounts)
# that must NOT appear unless grounded in the actual transcript.
UNGROUNDED_COMMERCIAL_CLAIM_PATTERNS = [
    re.compile(r"\bwe have an active\b", re.IGNORECASE),
    re.compile(r"\bwe are running\b", re.IGNORECASE),
    re.compile(r"\bour active (trade |promotional )?(scheme|offer|discount)\b", re.IGNORECASE),
    re.compile(r"\bthis month['’]?s (scheme|offer|promo)\b", re.IGNORECASE),
    re.compile(r"\bbonus units?\b", re.IGNORECASE),
    re.compile(r"\bfree goods\b", re.IGNORECASE),
    re.compile(r"\bextra margin\b", re.IGNORECASE),
    re.compile(r"\badditional margin\b", re.IGNORECASE),
    re.compile(r"\b\d+\s*\+\s*\d+\b"),
    re.compile(r"\b\d+\s*%\s*(discount|off|margin)\b", re.IGNORECASE),
    re.compile(r"\border \d+\b.*\binstead of \d+\b", re.IGNORECASE),
]

MISSED_CLAIM_PATTERN = re.compile(
    r"\b(missed|did not|didn't|failed to|omitted|not discussed|never)\b",
    re.IGNORECASE,
)

GENERIC_OPEN_QUESTIONS: Dict[str, str] = {
    "business_performance": "How has your overall store footfall and counter business been trending over the past few weeks?",
    "current_demand": "What kind of customer or prescription demand are you seeing most strongly in this category right now?",
    "stock_availability": "Are there any key SKUs or pack sizes on your shelves running low or close to stock-out today?",
    "competitor_activity": "Which competing brands are customers asking for most often, and what trends are you seeing in this category?",
    "pricing_concerns": "Do you have any feedback or concerns regarding current wholesale rates, MRP, or trade margins?",
    "product_requirements": "Are there any specific pack sizes, formulations, or additional SKUs your customers have been asking for?",
    "promotional_schemes": "Are there any trade scheme formats or volume support options that typically help you stock more of your fast-moving SKUs?",
    "product_movement": "Which SKUs are moving fastest off your shelf, and are any slow-moving items needing attention?",
    "objections": "Is there anything holding you back from stocking or increasing quantities on any of these products?",
    "order_replenishment_opportunities": "Based on your current shelf stock and movement, what quantities would you like to plan for your next replenishment order?",
}

DEFAULT_GENERIC_QUESTION = (
    "Could you share your thoughts on how we can better support your store's needs on this topic during our next visit?"
)


class CoachingService:
    """Generates prioritized, strictly evidence-grounded coaching feedback (strengths + gaps)."""

    def __init__(self, gemini_client: Optional[GeminiClientWrapper] = None) -> None:
        self.gemini_client = gemini_client or GeminiClientWrapper()

    def generate_coaching(
        self,
        *,
        transcript: TranscriptData,
        intelligence: ConversationIntelligenceData,
        checklist: ChecklistEvaluationData,
        visit_id: Optional[str] = None,
    ) -> CoachingData:
        """Generate actionable coaching grounded in verified transcript and checklist gaps."""
        coaching, _ = self.generate_coaching_with_usage(
            transcript=transcript,
            intelligence=intelligence,
            checklist=checklist,
            visit_id=visit_id,
        )
        return coaching

    def generate_coaching_with_usage(
        self,
        *,
        transcript: TranscriptData,
        intelligence: ConversationIntelligenceData,
        checklist: ChecklistEvaluationData,
        visit_id: Optional[str] = None,
    ) -> Tuple[CoachingData, Dict[str, Any]]:
        """Generate grounded coaching and return (CoachingData, usage_meta)."""
        compact_transcript = {
            "primary_language": transcript.primary_language,
            "needs_human_review": transcript.needs_human_review,
            "full_transcript": transcript.full_transcript,
        }
        compact_checklist = {
            "summary": checklist.summary.model_dump(),
            "covered_items": [
                {
                    "activity_id": item.activity_id,
                    "name": item.name,
                    "evidence": item.evidence,
                }
                for item in checklist.items
                if item.status == ChecklistStatus.COVERED_AND_ANSWERED
            ],
            "gaps": [
                {
                    "activity_id": g.activity_id,
                    "name": g.name,
                    "status": g.status.value,
                    "evidence": g.evidence,
                    "rationale": g.rationale,
                }
                for g in checklist.gaps
            ],
        }
        prompt = build_coaching_prompt(
            transcript_payload=compact_transcript,
            intelligence_payload=intelligence.model_dump(),
            checklist_result_payload=compact_checklist,
        )

        ai_response, usage_meta = self.gemini_client.generate_structured_with_meta(
            contents=prompt,
            response_schema=GeminiCoachingResponse,
            temperature=0.1,
        )

        coaching_data = self.finalize_from_draft(
            draft_coaching=ai_response,
            transcript=transcript,
            intelligence=intelligence,
            checklist=checklist,
            visit_id=visit_id,
        )
        return coaching_data, usage_meta

    def finalize_from_draft(
        self,
        *,
        draft_coaching: GeminiCoachingResponse,
        transcript: TranscriptData,
        intelligence: ConversationIntelligenceData,
        checklist: ChecklistEvaluationData,
        visit_id: Optional[str] = None,
    ) -> CoachingData:
        """Apply deterministic grounding, strength checks, and checklist sync with zero LLM calls."""
        item_by_id = {item.activity_id: item for item in checklist.items}
        gap_by_activity = {gap.activity_id: gap for gap in checklist.gaps}

        # Filter out contradictory recommendations claiming a COVERED_AND_ANSWERED item was missed
        filtered_raw_recs = self._filter_contradictory_recommendations(
            list(draft_coaching.recommendations),
            item_by_id=item_by_id,
        )

        # Ensure any gap revealed by deterministic ChecklistService guardrails is covered
        covered_gap_ids = {
            r.activity_id for r in filtered_raw_recs if r.activity_id in gap_by_activity
        }
        missing_gaps = [g for g in checklist.gaps if g.activity_id not in covered_gap_ids]
        if missing_gaps:
            missing_eval = checklist.model_copy(update={"gaps": missing_gaps})
            filtered_raw_recs.extend(self._synthesize_fallback_gap_recommendations(missing_eval))

        if not filtered_raw_recs and checklist.gaps:
            filtered_raw_recs = self._synthesize_fallback_gap_recommendations(checklist)

        sorted_recs = sorted(filtered_raw_recs, key=lambda r: PRIORITY_ORDER.get(r.priority, 3))

        transcript_text_lower = (transcript.full_transcript or "").lower()

        recommendations: List[CoachingRecommendation] = []
        for idx, rec in enumerate(sorted_recs, start=1):
            sanitized_rec, grounding_note = self._enforce_evidence_grounding(
                rec=rec,
                transcript_text_lower=transcript_text_lower,
                checklist_gap=gap_by_activity.get(rec.activity_id or ""),
            )
            recommendations.append(
                CoachingRecommendation(
                    recommendation_id=f"rec-{idx}-{uuid.uuid4().hex[:8]}",
                    priority=sanitized_rec.priority,
                    activity_id=sanitized_rec.activity_id,
                    identified_gap=sanitized_rec.identified_gap.strip(),
                    evidence=(
                        sanitized_rec.evidence.strip()
                        if sanitized_rec.evidence and sanitized_rec.evidence.strip()
                        else None
                    ),
                    recommended_action=sanitized_rec.recommended_action.strip(),
                    reason=sanitized_rec.reason.strip(),
                    suggested_question=sanitized_rec.suggested_question.strip(),
                    implementation_status=ImplementationStatus.PENDING,
                    is_simulated=False,
                    grounding_note=grounding_note,
                )
            )

        strengths = self._build_grounded_strengths(
            ai_strengths=list(draft_coaching.strengths),
            checklist=checklist,
        )

        high_count = sum(1 for r in recommendations if r.priority == CoachingPriority.HIGH)
        medium_count = sum(1 for r in recommendations if r.priority == CoachingPriority.MEDIUM)
        low_count = sum(1 for r in recommendations if r.priority == CoachingPriority.LOW)

        summary_text = (draft_coaching.coaching_summary or "").strip()
        if not summary_text:
            summary_text = "Coaching feedback grounded in transcript evidence and deterministic checklist gaps."

        return CoachingData(
            visit_id=visit_id,
            coaching_summary=summary_text,
            strengths=strengths,
            total_recommendations=len(recommendations),
            high_priority_count=high_count,
            medium_priority_count=medium_count,
            low_priority_count=low_count,
            recommendations=recommendations,
        )

    @staticmethod
    def _filter_contradictory_recommendations(
        recs: List[GeminiCoachingRecommendation],
        *,
        item_by_id: Dict[str, Any],
    ) -> List[GeminiCoachingRecommendation]:
        """Prevent coaching from recommending an activity as missed if it was COVERED_AND_ANSWERED."""
        filtered: List[GeminiCoachingRecommendation] = []
        for rec in recs:
            act_id = rec.activity_id or ""
            item = item_by_id.get(act_id)
            if item is not None and item.status == ChecklistStatus.COVERED_AND_ANSWERED:
                # Never allow a recommendation claiming a covered activity was missed
                if MISSED_CLAIM_PATTERN.search(rec.identified_gap or ""):
                    continue
                if rec.priority != CoachingPriority.LOW:
                    continue
            filtered.append(rec)
        return filtered

    @staticmethod
    def _build_grounded_strengths(
        *,
        ai_strengths: List[CoachingStrength],
        checklist: ChecklistEvaluationData,
    ) -> List[CoachingStrength]:
        covered_items = [
            item
            for item in checklist.items
            if item.status == ChecklistStatus.COVERED_AND_ANSWERED and item.evidence
        ]
        covered_ids = {item.activity_id for item in covered_items}

        valid_strengths = [
            s
            for s in ai_strengths
            if s.evidence
            and s.evidence.strip()
            and (s.activity_id is None or s.activity_id in covered_ids)
        ]
        if valid_strengths:
            return valid_strengths

        # Deterministic fallback so completed behaviors are always recognized
        synthesized: List[CoachingStrength] = []
        for item in covered_items[:3]:
            synthesized.append(
                CoachingStrength(
                    activity_id=item.activity_id,
                    behavior=f"Effectively covered '{item.name}' during the store visit.",
                    evidence=item.evidence or "",
                    impact=item.rationale,
                )
            )
        return synthesized

    @classmethod
    def _enforce_evidence_grounding(
        cls,
        *,
        rec: GeminiCoachingRecommendation,
        transcript_text_lower: str,
        checklist_gap,
    ) -> Tuple[GeminiCoachingRecommendation, str]:
        """Prevent ungrounded commercial offers (invented schemes, discounts, bonus slabs)."""
        activity_id = rec.activity_id or ""
        suggested_question = rec.suggested_question.strip()
        recommended_action = rec.recommended_action.strip()
        reason = rec.reason.strip()
        evidence = rec.evidence.strip() if rec.evidence and rec.evidence.strip() else None

        if checklist_gap is not None and checklist_gap.status == ChecklistStatus.MISSED:
            evidence = f"No discussion observed in transcript for '{checklist_gap.name}'."
        elif checklist_gap is not None and checklist_gap.evidence and not evidence:
            evidence = checklist_gap.evidence

        sanitized_fields: List[str] = []

        if cls._has_ungrounded_commercial_claim(suggested_question, transcript_text_lower):
            suggested_question = GENERIC_OPEN_QUESTIONS.get(
                activity_id,
                DEFAULT_GENERIC_QUESTION,
            )
            sanitized_fields.append("suggested_question")

        if cls._has_ungrounded_commercial_claim(recommended_action, transcript_text_lower):
            if checklist_gap is not None:
                recommended_action = (
                    f"Explicitly explore '{checklist_gap.name}' during the next visit using open-ended discovery "
                    "and only share verified company offers."
                )
            else:
                recommended_action = (
                    "Address this missed discovery area on the next visit without assuming unstated commercial terms."
                )
            sanitized_fields.append("recommended_action")

        if cls._has_ungrounded_commercial_claim(reason, transcript_text_lower):
            reason = (
                "Covering this checklist area ensures complete store discovery and avoids missed commercial insights."
            )
            sanitized_fields.append("reason")

        if sanitized_fields:
            note = (
                "Sanitized ungrounded commercial offer claim(s) in "
                + ", ".join(sanitized_fields)
                + "; replaced with generic discovery guidance."
            )
        elif checklist_gap is not None and checklist_gap.status == ChecklistStatus.MISSED:
            note = "Grounded in missed checklist activity; no offer claims assumed."
        else:
            note = "Grounded in verified transcript evidence and checklist evaluation."

        return (
            GeminiCoachingRecommendation(
                priority=rec.priority,
                activity_id=rec.activity_id,
                identified_gap=rec.identified_gap,
                evidence=evidence,
                recommended_action=recommended_action,
                reason=reason,
                suggested_question=suggested_question,
            ),
            note,
        )

    @staticmethod
    def _has_ungrounded_commercial_claim(text: str, transcript_text_lower: str) -> bool:
        for pattern in UNGROUNDED_COMMERCIAL_CLAIM_PATTERNS:
            for match in pattern.finditer(text):
                matched_phrase = match.group(0).strip().lower()
                if matched_phrase and matched_phrase not in transcript_text_lower:
                    return True
        return False

    @staticmethod
    def _synthesize_fallback_gap_recommendations(
        checklist: ChecklistEvaluationData,
    ) -> List[GeminiCoachingRecommendation]:
        """Deterministic safety net ensuring identified checklist gaps always yield coaching."""
        fallback: List[GeminiCoachingRecommendation] = []
        for gap in checklist.gaps:
            is_missed = gap.status == ChecklistStatus.MISSED
            priority = CoachingPriority.HIGH if is_missed else CoachingPriority.MEDIUM
            evidence = (
                gap.evidence
                if gap.evidence
                else f"No discussion observed in transcript for '{gap.name}'."
            )
            fallback.append(
                GeminiCoachingRecommendation(
                    priority=priority,
                    activity_id=gap.activity_id,
                    identified_gap=(
                        f"Missed '{gap.name}' during visit."
                        if is_missed
                        else f"Discussed '{gap.name}' incompletely without clear resolution."
                    ),
                    evidence=evidence,
                    recommended_action=(
                        f"Explicitly cover '{gap.name}' on the next store visit and document the retailer's response."
                    ),
                    reason=gap.description,
                    suggested_question=GENERIC_OPEN_QUESTIONS.get(
                        gap.activity_id,
                        DEFAULT_GENERIC_QUESTION,
                    ),
                )
            )
        return fallback
