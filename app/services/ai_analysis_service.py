"""Structured conversation intelligence, speaker attribution, and checklist evidence extraction."""

import re
from typing import Any, Dict, List, Optional, Tuple

from app.core.prompts import build_conversation_analysis_prompt
from app.models.schemas import (
    ChecklistStatus,
    CombinedVisitAnalysisResponse,
    ConversationIntelligenceData,
    GeminiChecklistAssessment,
    GeminiConversationAnalysisResponse,
    InformationType,
    InsightItem,
    InternalChecklistSubstatus,
    SegmentSpeakerAttribution,
    SpeakerRole,
    TranscriptData,
    TranscriptSegment,
)
from app.services.gemini_client import GeminiClientWrapper

ORDER_PROPOSAL_PATTERN = re.compile(
    r"\b(?:send|deliver|dispatch|book|supply|order|bring)\b.*\b(?:\d+|one|two|three|four|five|six|ten|dozen)\b.*\b(?:box(?:es)?|packs?|strips?|bottles?|pieces?|units?|\d+\s*(?:g|gm|ml|mg))\b",
    re.IGNORECASE,
)
DELIVERY_COMMITMENT_PATTERN = re.compile(
    r"\b(?:tomorrow|today|morning|evening|this week|dispatch|deliver(?:y)?|send\s+(?:it|them|two|one|\d+))\b",
    re.IGNORECASE,
)
NUMBER_PATTERN = re.compile(r"\b\d+(?:\.\d+)?\b")
UNCERTAIN_NOTE = (
    "Extracted from or overlapping a low-confidence transcript segment; verify product names and quantities before treating as verified fact."
)


class AIAnalysisService:
    """Analyzes transcripts via LLM for speaker roles, 14 intelligence areas, and checklist classifications."""

    def __init__(self, gemini_client: Optional[GeminiClientWrapper] = None) -> None:
        self.gemini_client = gemini_client or GeminiClientWrapper()

    def analyze_conversation(
        self,
        transcript: TranscriptData,
        checklist_activities: List[Dict[str, Any]],
    ) -> GeminiConversationAnalysisResponse:
        """Analyze transcript and return speaker attributions, intelligence, and checklist classifications."""
        result, _ = self.analyze_conversation_with_usage(transcript, checklist_activities)
        return result

    def analyze_conversation_with_usage(
        self,
        transcript: TranscriptData,
        checklist_activities: List[Dict[str, Any]],
        *,
        include_coaching: bool = False,
    ) -> Tuple[GeminiConversationAnalysisResponse, Dict[str, Any]]:
        """Analyze transcript and return (analysis_response, usage_meta)."""
        indexed_segments = [
            {
                "segment_index": idx,
                "start_timestamp": seg.start_timestamp,
                "end_timestamp": seg.end_timestamp,
                "text": seg.text,
                **({"is_uncertain": True} if seg.is_uncertain else {}),
                **({"uncertainty_reason": seg.uncertainty_reason} if seg.uncertainty_reason else {}),
            }
            for idx, seg in enumerate(transcript.segments)
        ]

        transcript_payload = {
            "primary_language": transcript.primary_language,
            "timestamps_preserved": transcript.timestamps_preserved,
            "needs_human_review": transcript.needs_human_review,
            "segments": indexed_segments,
            **(
                {"full_transcript": transcript.full_transcript}
                if not indexed_segments
                else {}
            ),
        }

        compact_activities = [
            {
                "id": act["id"],
                "name": act["name"],
                "description": act["description"],
            }
            for act in checklist_activities
        ]

        prompt = build_conversation_analysis_prompt(
            transcript_payload=transcript_payload,
            checklist_activities=compact_activities,
            include_coaching=include_coaching,
        )

        schema_cls = (
            CombinedVisitAnalysisResponse
            if include_coaching
            else GeminiConversationAnalysisResponse
        )

        raw_result, usage_meta = self.gemini_client.generate_structured_with_meta(
            contents=prompt,
            response_schema=schema_cls,
            temperature=0.1,
        )

        safe_intelligence = self._annotate_uncertain_intelligence(
            raw_result.conversation_intelligence,
            transcript,
        )
        safe_intelligence, normalized_assessments = self._enforce_order_replenishment_detection(
            transcript=transcript,
            intelligence=safe_intelligence,
            assessments=self._normalize_assessments(
                raw_result.checklist_assessments,
                checklist_activities,
            ),
        )

        if include_coaching and isinstance(raw_result, CombinedVisitAnalysisResponse):
            return (
                CombinedVisitAnalysisResponse(
                    speaker_attributions=raw_result.speaker_attributions,
                    conversation_intelligence=safe_intelligence,
                    checklist_assessments=normalized_assessments,
                    draft_coaching=raw_result.draft_coaching,
                ),
                usage_meta,
            )

        return (
            GeminiConversationAnalysisResponse(
                speaker_attributions=raw_result.speaker_attributions,
                conversation_intelligence=safe_intelligence,
                checklist_assessments=normalized_assessments,
            ),
            usage_meta,
        )

    @staticmethod
    def apply_speaker_attributions(
        transcript: TranscriptData,
        attributions: List[SegmentSpeakerAttribution],
    ) -> TranscriptData:
        """Attach speaker roles onto segments while preserving verbatim text, timestamps, and uncertainty flags."""
        if not transcript.segments or not attributions:
            return transcript

        by_index = {attr.segment_index: attr for attr in attributions}
        updated_segments: List[TranscriptSegment] = []
        lines: List[str] = []
        identified_any = False

        for idx, seg in enumerate(transcript.segments):
            attr = by_index.get(idx)
            speaker = attr.speaker if attr else seg.speaker
            note = (
                attr.speaker_confidence_note.strip()
                if attr and attr.speaker_confidence_note and attr.speaker_confidence_note.strip()
                else seg.speaker_confidence_note
            )
            if speaker in (SpeakerRole.REPRESENTATIVE, SpeakerRole.RETAILER):
                identified_any = True

            updated_seg = TranscriptSegment(
                speaker=speaker,
                speaker_confidence_note=note,
                start_timestamp=seg.start_timestamp,
                end_timestamp=seg.end_timestamp,
                text=seg.text,
                is_uncertain=seg.is_uncertain,
                confidence_score=seg.confidence_score,
                uncertainty_reason=seg.uncertainty_reason,
            )
            updated_segments.append(updated_seg)

            ts_prefix = f"[{seg.start_timestamp}] " if seg.start_timestamp else ""
            if speaker != SpeakerRole.UNKNOWN:
                speaker_label = "Representative" if speaker == SpeakerRole.REPRESENTATIVE else "Retailer"
                lines.append(f"{ts_prefix}{speaker_label}: {seg.text}")
            else:
                lines.append(f"{ts_prefix}{seg.text}")

        return transcript.model_copy(
            update={
                "speaker_identification_feasible": identified_any,
                "segments": updated_segments,
                "full_transcript": "\n".join(lines),
            }
        )

    @staticmethod
    def _annotate_uncertain_intelligence(
        intelligence: ConversationIntelligenceData,
        transcript: TranscriptData,
    ) -> ConversationIntelligenceData:
        """Ensure uncertain transcript segments/quantities are never presented as verified facts."""
        uncertain_segments = [seg for seg in transcript.segments if seg.is_uncertain]
        if not uncertain_segments:
            return intelligence

        uncertain_texts = [seg.text.lower() for seg in uncertain_segments if seg.text]
        uncertain_numbers = {
            num for txt in uncertain_texts for num in NUMBER_PATTERN.findall(txt)
        }
        uncertain_timestamps = {
            seg.start_timestamp for seg in uncertain_segments if seg.start_timestamp
        }

        def _overlaps_uncertain(text_blobs: List[Optional[str]]) -> bool:
            combined = " ".join(b for b in text_blobs if b).lower()
            if not combined:
                return False
            if any(ts and f"[{ts}]" in combined for ts in uncertain_timestamps):
                return True
            if any(
                num in uncertain_numbers for num in NUMBER_PATTERN.findall(combined)
            ):
                return True
            for utext in uncertain_texts:
                tokens = [t for t in re.findall(r"[a-z0-9]+", utext) if len(t) >= 4]
                if len(tokens) >= 2 and sum(1 for t in tokens if t in combined) >= 2:
                    return True
            return False

        updated_data: Dict[str, Any] = {}
        for field_name in ConversationIntelligenceData.model_fields:
            items = getattr(intelligence, field_name)
            if field_name == "questions_asked":
                new_qas = []
                for qa in items:
                    if _overlaps_uncertain([qa.question, qa.retailer_response, qa.timestamp]):
                        new_qas.append(
                            qa.model_copy(update={"information_type": InformationType.INFERRED})
                        )
                    else:
                        new_qas.append(qa)
                updated_data[field_name] = new_qas
                continue

            new_items: List[InsightItem] = []
            for item in items:
                if _overlaps_uncertain([item.summary, item.evidence]):
                    existing_note = (item.confidence_note or "").strip()
                    note = (
                        f"{existing_note} {UNCERTAIN_NOTE}".strip()
                        if existing_note and UNCERTAIN_NOTE not in existing_note
                        else (existing_note or UNCERTAIN_NOTE)
                    )
                    new_items.append(
                        item.model_copy(
                            update={
                                "information_type": InformationType.INFERRED,
                                "confidence_note": note,
                            }
                        )
                    )
                else:
                    new_items.append(item)
            updated_data[field_name] = new_items

        return ConversationIntelligenceData(**updated_data)

    @staticmethod
    def _enforce_order_replenishment_detection(
        *,
        transcript: TranscriptData,
        intelligence: ConversationIntelligenceData,
        assessments: List[GeminiChecklistAssessment],
    ) -> Tuple[ConversationIntelligenceData, List[GeminiChecklistAssessment]]:
        """Ensure explicit order/delivery proposals (e.g. 'send two boxes of 30g' + 'tomorrow morning') are never missed."""
        full_text = transcript.full_transcript or ""
        matching_quotes: List[str] = []
        has_proposal = False
        has_delivery = False

        for seg in transcript.segments:
            seg_text = (seg.text or "").strip()
            if not seg_text:
                continue
            ts = f"[{seg.start_timestamp}] " if seg.start_timestamp else ""
            if ORDER_PROPOSAL_PATTERN.search(seg_text):
                has_proposal = True
                matching_quotes.append(f"{ts}{seg_text}")
            if DELIVERY_COMMITMENT_PATTERN.search(seg_text):
                has_delivery = True
                quote = f"{ts}{seg_text}"
                if quote not in matching_quotes:
                    matching_quotes.append(quote)

        if not has_proposal and ORDER_PROPOSAL_PATTERN.search(full_text):
            has_proposal = True
        if not has_delivery and DELIVERY_COMMITMENT_PATTERN.search(full_text):
            has_delivery = True

        # Update intelligence if order/delivery was explicitly present in transcript but omitted
        new_orders = list(intelligence.order_replenishment_opportunities)
        new_commitments = list(intelligence.commitments)
        evidence_quote = " / ".join(matching_quotes[:2]) if matching_quotes else None

        if (has_proposal or has_delivery) and not new_orders and evidence_quote:
            is_uncertain_order = any(
                seg.is_uncertain and (
                    ORDER_PROPOSAL_PATTERN.search(seg.text or "")
                    or DELIVERY_COMMITMENT_PATTERN.search(seg.text or "")
                )
                for seg in transcript.segments
            )
            new_orders.append(
                InsightItem(
                    summary="Order/replenishment proposal and delivery discussion identified in conversation.",
                    information_type=(
                        InformationType.INFERRED
                        if is_uncertain_order
                        else InformationType.EXPLICITLY_STATED
                    ),
                    evidence=evidence_quote,
                    confidence_note=UNCERTAIN_NOTE if is_uncertain_order else None,
                )
            )

        if has_delivery and not new_commitments and evidence_quote:
            new_commitments.append(
                InsightItem(
                    summary="Delivery commitment discussed in conversation.",
                    information_type=InformationType.EXPLICITLY_STATED,
                    evidence=evidence_quote,
                )
            )

        updated_intelligence = intelligence.model_copy(
            update={
                "order_replenishment_opportunities": new_orders,
                "commitments": new_commitments,
            }
        )

        # Ensure checklist does not wrongly mark order_replenishment_opportunities as MISSED
        updated_assessments: List[GeminiChecklistAssessment] = []
        for item in assessments:
            if item.activity_id == "order_replenishment_opportunities" and (
                item.status == ChecklistStatus.MISSED
                or (
                    item.status == ChecklistStatus.NOT_APPLICABLE_OR_INSUFFICIENT_EVIDENCE
                    and item.internal_substatus != InternalChecklistSubstatus.INSUFFICIENT_EVIDENCE
                )
            ):
                if has_proposal and has_delivery and evidence_quote:
                    updated_assessments.append(
                        GeminiChecklistAssessment(
                            activity_id="order_replenishment_opportunities",
                            status=ChecklistStatus.COVERED_AND_ANSWERED,
                            internal_substatus=InternalChecklistSubstatus.COVERED_AND_ANSWERED,
                            evidence=evidence_quote,
                            rationale=(
                                "Conversation includes an order/replenishment proposal with quantities and a delivery commitment."
                            ),
                        )
                    )
                    continue
                elif (has_proposal or new_orders) and (evidence_quote or new_orders[0].evidence):
                    ev = evidence_quote or new_orders[0].evidence
                    updated_assessments.append(
                        GeminiChecklistAssessment(
                            activity_id="order_replenishment_opportunities",
                            status=ChecklistStatus.DISCUSSED_BUT_INCOMPLETE,
                            internal_substatus=InternalChecklistSubstatus.DISCUSSED_BUT_INCOMPLETE,
                            evidence=ev,
                            rationale=(
                                "Replenishment/order was proposed without a fully confirmed closing commitment."
                            ),
                        )
                    )
                    continue
            updated_assessments.append(item)

        return updated_intelligence, updated_assessments

    @staticmethod
    def _normalize_assessments(
        assessments: List[GeminiChecklistAssessment],
        checklist_activities: List[Dict[str, Any]],
    ) -> List[GeminiChecklistAssessment]:
        by_id = {item.activity_id: item for item in assessments}
        normalized: List[GeminiChecklistAssessment] = []

        for activity in checklist_activities:
            activity_id = activity["id"]
            if activity_id in by_id:
                item = by_id[activity_id]
                evidence = item.evidence.strip() if item.evidence else None
                substatus = item.internal_substatus
                if substatus is None:
                    substatus = _default_internal_substatus(item.status)
                normalized.append(
                    GeminiChecklistAssessment(
                        activity_id=activity_id,
                        status=item.status,
                        internal_substatus=substatus,
                        evidence=evidence or None,
                        rationale=item.rationale.strip()
                        or "Evaluated from transcript evidence.",
                    )
                )
            else:
                normalized.append(
                    GeminiChecklistAssessment(
                        activity_id=activity_id,
                        status=ChecklistStatus.NOT_APPLICABLE_OR_INSUFFICIENT_EVIDENCE,
                        internal_substatus=InternalChecklistSubstatus.INSUFFICIENT_EVIDENCE,
                        evidence=None,
                        rationale=(
                            "Insufficient evidence or omitted during conversation analysis."
                        ),
                    )
                )
        return normalized


def _default_internal_substatus(status: ChecklistStatus) -> InternalChecklistSubstatus:
    mapping = {
        ChecklistStatus.COVERED_AND_ANSWERED: InternalChecklistSubstatus.COVERED_AND_ANSWERED,
        ChecklistStatus.DISCUSSED_BUT_INCOMPLETE: InternalChecklistSubstatus.DISCUSSED_BUT_INCOMPLETE,
        ChecklistStatus.MISSED: InternalChecklistSubstatus.MISSED,
        ChecklistStatus.NOT_APPLICABLE_OR_INSUFFICIENT_EVIDENCE: InternalChecklistSubstatus.NOT_APPLICABLE,
    }
    return mapping[status]
