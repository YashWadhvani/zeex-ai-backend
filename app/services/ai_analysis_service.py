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
    r"\b(?:send|deliver|dispatch|book|supply|order|bring|add)\b.*\b(?:\d+|one|two|three|four|five|six|ten|dozen)\b.*\b(?:box(?:es)?|packs?|strips?|bottles?|pieces?|units?|\d+\s*(?:g|gm|ml|mg))\b",
    re.IGNORECASE,
)
DELIVERY_COMMITMENT_PATTERN = re.compile(
    r"\b(?:tomorrow|today|morning|evening|this week|dispatch|deliver(?:y)?|in the app|send\s+(?:it|them|two|one|\d+))\b",
    re.IGNORECASE,
)
STOCK_CHECK_QUERY_PATTERN = re.compile(
    r"\b(?:in\s+stock|stock\s+right\s+now|how\s+many\b.*\b(?:bottles?|strips?|boxes?|packs?|pieces?)|how\s+much\b.*\b(?:stock|left)|stock\s+level)\b",
    re.IGNORECASE,
)
STOCK_LEVEL_ANSWER_PATTERN = re.compile(
    r"\b\d+\s+(?:strips?|tips?|steps?|bottles?|boxes?|packs?|pieces?|units?)\s+(?:are\s+)?left\b|\b(?:out\s+of\s+stock|in\s+stock)\b",
    re.IGNORECASE,
)
PACK_OR_SKU_PATTERN = re.compile(
    r"\b\d+\s*(?:ml|mg|g|gm)\b|\b(?:parasip|omnispray|pen\s*spray|pain\s*spray|spray|strips?|bottles?|boxes?|packs?|tablets?|capsules?)\b",
    re.IGNORECASE,
)
SKU_NEED_PATTERN = re.compile(
    r"\b(?:send\s+me|need\s+(?:fast|fastly|urgent|urgently|this\s+week|more|\d+)|will\s+add\s+\d+|want\s+more|require\w*)\b",
    re.IGNORECASE,
)
PRODUCT_MOVEMENT_PATTERN = re.compile(
    r"\b(?:sell\s+in\s+a\s+month|how\s+many\s+(?:pieces|units|boxes|strips|bottles)\s+(?:will\s+you\s+)?sell|pieces?\s+(?:a|per)\s+month|units?\s+(?:a|per)\s+month|per\s+month|monthly\s+sales|fast[- ]moving|slow[- ]moving|sell[- ]through|repeat\s+orders?)\b",
    re.IGNORECASE,
)
DEMAND_DRIVER_PATTERN = re.compile(
    r"\b(?:patient\s+demand|customer\s+demand|seasonal\s+(?:demand|trend)|prescription\s+velocity|prescriptions?|walk[- ]in\s+demand)\b",
    re.IGNORECASE,
)
OBJECTION_CUE_PATTERN = re.compile(
    r"\b(?:too\s+expensive|high\s+price|low\s+margin|complaint|problem|issue|not\s+moving|won't\s+buy|don't\s+want|already\s+have\s+enough|damaged|expired)\b",
    re.IGNORECASE,
)
GREETING_ADDRESSEE_PATTERN = re.compile(
    r"\b(?:hi|hello|hey|good\s+(?:morning|afternoon|evening)),?\s+([A-Z][a-z]{2,20})\b"
)
THANKS_ADDRESSEE_PATTERN = re.compile(
    r"\b(?:thank\s+you|thanks),?\s+([A-Z][a-z]{2,20})\b"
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
        dialogue_lines: List[str] = []
        for idx, seg in enumerate(transcript.segments):
            ts = (
                f"{seg.start_timestamp}-{seg.end_timestamp}"
                if seg.start_timestamp
                else "unknown"
            )
            uncertain_tag = (
                f" [UNCERTAIN: {seg.uncertainty_reason or 'verify audio'}]"
                if seg.is_uncertain
                else ""
            )
            dialogue_lines.append(f"[{idx}] {ts} | {seg.text}{uncertain_tag}")

        transcript_payload = {
            "primary_language": transcript.primary_language,
            "timestamps_preserved": transcript.timestamps_preserved,
            "needs_human_review": transcript.needs_human_review,
            "dialogue_lines": dialogue_lines,
            **(
                {"full_transcript": transcript.full_transcript}
                if not dialogue_lines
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
                transcript=transcript,
            ),
        )
        safe_intelligence, normalized_assessments = self._verify_checklist_against_transcript(
            transcript=transcript,
            intelligence=safe_intelligence,
            assessments=normalized_assessments,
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

        updated_segments = AIAnalysisService._harmonize_greeting_roles(updated_segments)
        lines = []
        identified_any = False
        for updated_seg in updated_segments:
            speaker = updated_seg.speaker
            if speaker in (SpeakerRole.REPRESENTATIVE, SpeakerRole.RETAILER):
                identified_any = True
            ts_prefix = (
                f"[{updated_seg.start_timestamp}] "
                if updated_seg.start_timestamp
                else ""
            )
            if speaker != SpeakerRole.UNKNOWN:
                speaker_label = (
                    "Representative"
                    if speaker == SpeakerRole.REPRESENTATIVE
                    else "Retailer"
                )
                lines.append(f"{ts_prefix}{speaker_label}: {updated_seg.text}")
            else:
                lines.append(f"{ts_prefix}{updated_seg.text}")

        return transcript.model_copy(
            update={
                "speaker_identification_feasible": identified_any,
                "segments": updated_segments,
                "full_transcript": "\n".join(lines),
            }
        )

    @staticmethod
    def _harmonize_greeting_roles(
        segments: List[TranscriptSegment],
    ) -> List[TranscriptSegment]:
        """Keep opening/closing addressee roles consistent with who runs the stock/order checkup."""
        if len(segments) < 4:
            return segments

        opening_hits: List[Tuple[int, str]] = []
        for idx in range(min(3, len(segments))):
            m = GREETING_ADDRESSEE_PATTERN.search(segments[idx].text or "")
            if m:
                opening_hits.append((idx, m.group(1)))

        closing_hits: List[Tuple[int, str]] = []
        for idx in range(max(0, len(segments) - 5), len(segments)):
            m = THANKS_ADDRESSEE_PATTERN.search(segments[idx].text or "")
            if m:
                closing_hits.append((idx, m.group(1)))

        if not opening_hits or not closing_hits:
            return segments

        # Identify which addressee name appears in both opening greeting and closing thanks
        # right near a representative action (e.g. "order that in the app")
        opening_names = {name.lower(): name for _, name in opening_hits}
        rep_addressed_name: Optional[str] = None
        for close_idx, close_name in closing_hits:
            lower_name = close_name.lower()
            if lower_name in opening_names:
                prior_window = " ".join(
                    (segments[j].text or "")
                    for j in range(max(0, close_idx - 2), close_idx + 1)
                )
                prior_is_rep = any(
                    segments[j].speaker == SpeakerRole.REPRESENTATIVE
                    and re.search(r"\b(?:order|app|add|send|check)\b", segments[j].text or "", re.IGNORECASE)
                    for j in range(max(0, close_idx - 2), close_idx)
                )
                if prior_is_rep or STOCK_CHECK_QUERY_PATTERN.search(prior_window):
                    rep_addressed_name = lower_name
                    break

        if not rep_addressed_name:
            return segments

        harmonized = list(segments)
        for idx, seg in enumerate(harmonized):
            text = seg.text or ""
            greet_m = GREETING_ADDRESSEE_PATTERN.search(text)
            thanks_m = THANKS_ADDRESSEE_PATTERN.search(text)
            addressed = (greet_m or thanks_m).group(1).lower() if (greet_m or thanks_m) else None
            if addressed is None:
                continue
            target_role = (
                SpeakerRole.REPRESENTATIVE
                if addressed == rep_addressed_name
                else SpeakerRole.RETAILER
            )
            if seg.speaker != target_role:
                harmonized[idx] = seg.model_copy(update={"speaker": target_role})
        return harmonized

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

        # Ensure checklist does not wrongly mark order_replenishment_opportunities as MISSED or NA
        has_clear_order_seg = any(
            not seg.is_uncertain
            and "[inaudible]" not in (seg.text or "").lower()
            and (
                ORDER_PROPOSAL_PATTERN.search(seg.text or "")
                or DELIVERY_COMMITMENT_PATTERN.search(seg.text or "")
            )
            for seg in transcript.segments
        )
        updated_assessments: List[GeminiChecklistAssessment] = []
        for item in assessments:
            if item.activity_id == "order_replenishment_opportunities":
                if (
                    item.status in (ChecklistStatus.COVERED_AND_ANSWERED, ChecklistStatus.DISCUSSED_BUT_INCOMPLETE)
                    and not (item.evidence or "").strip()
                    and evidence_quote
                ):
                    updated_assessments.append(item.model_copy(update={"evidence": evidence_quote}))
                    continue
                is_wrongly_missed_or_na = item.status == ChecklistStatus.MISSED or (
                    item.status == ChecklistStatus.NOT_APPLICABLE_OR_INSUFFICIENT_EVIDENCE
                    and (
                        item.internal_substatus != InternalChecklistSubstatus.INSUFFICIENT_EVIDENCE
                        or has_clear_order_seg
                    )
                )
                if is_wrongly_missed_or_na:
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
    def _verify_checklist_against_transcript(
        *,
        transcript: TranscriptData,
        intelligence: ConversationIntelligenceData,
        assessments: List[GeminiChecklistAssessment],
    ) -> Tuple[ConversationIntelligenceData, List[GeminiChecklistAssessment]]:
        """Safeguard core transcript-verifiable checklist items so explicit dialogue is never missed."""
        segments = transcript.segments or []
        if not segments:
            return intelligence, assessments

        clear_segments = {
            id(seg)
            for seg in segments
            if seg.text and "[inaudible]" not in seg.text.lower() and not seg.is_uncertain
        }
        na_count = sum(
            1
            for item in assessments
            if item.status == ChecklistStatus.NOT_APPLICABLE_OR_INSUFFICIENT_EVIDENCE
        )
        call_is_clear = len(clear_segments) >= 3
        has_objection_cues = any(OBJECTION_CUE_PATTERN.search(s.text or "") for s in segments)

        def _fmt(seg: TranscriptSegment) -> str:
            ts = f"[{seg.start_timestamp}] " if seg.start_timestamp else ""
            return f"{ts}{(seg.text or '').strip()}"

        def _is_upgradable(
            item: GeminiChecklistAssessment,
            matched_segs: List[TranscriptSegment],
        ) -> bool:
            if item.status == ChecklistStatus.MISSED:
                return True
            if item.status == ChecklistStatus.NOT_APPLICABLE_OR_INSUFFICIENT_EVIDENCE:
                if item.internal_substatus != InternalChecklistSubstatus.INSUFFICIENT_EVIDENCE:
                    return True
                if (call_is_clear and na_count >= 6) or any(
                    id(seg) in clear_segments for seg in matched_segs
                ):
                    return True
            return False

        stock_queries = [seg for seg in segments if STOCK_CHECK_QUERY_PATTERN.search(seg.text or "")]
        stock_answers = [seg for seg in segments if STOCK_LEVEL_ANSWER_PATTERN.search(seg.text or "")]
        pack_sku_segs = [seg for seg in segments if PACK_OR_SKU_PATTERN.search(seg.text or "")]
        need_segs = [seg for seg in segments if SKU_NEED_PATTERN.search(seg.text or "")]
        movement_segs = [seg for seg in segments if PRODUCT_MOVEMENT_PATTERN.search(seg.text or "")]
        demand_driver_segs = [seg for seg in segments if DEMAND_DRIVER_PATTERN.search(seg.text or "")]

        stock_evidence: Optional[str] = None
        stock_status: Optional[ChecklistStatus] = None
        if stock_queries and stock_answers:
            stock_status = ChecklistStatus.COVERED_AND_ANSWERED
            stock_evidence = f"{_fmt(stock_queries[0])} / {_fmt(stock_answers[0])}"
        elif stock_queries or stock_answers:
            stock_status = ChecklistStatus.DISCUSSED_BUT_INCOMPLETE
            stock_evidence = _fmt((stock_queries or stock_answers)[0])

        req_status: Optional[ChecklistStatus] = None
        req_evidence: Optional[str] = None
        if need_segs and (len(pack_sku_segs) >= 2 or any(PACK_OR_SKU_PATTERN.search(s.text or "") for s in need_segs)):
            req_status = ChecklistStatus.COVERED_AND_ANSWERED
            # Prefer a non-overlapping SKU probe segment + explicit need segment
            sku_probe = next((s for s in pack_sku_segs if s not in stock_queries and s not in need_segs), pack_sku_segs[0])
            req_evidence = (
                f"{_fmt(sku_probe)} / {_fmt(need_segs[0])}"
                if sku_probe is not need_segs[0]
                else _fmt(need_segs[0])
            )

        movement_status: Optional[ChecklistStatus] = None
        movement_evidence: Optional[str] = None
        movement_query_segs = [
            s for s in movement_segs if "?" in (s.text or "") or "how many" in (s.text or "").lower()
        ]
        movement_answer_segs = [
            s
            for s in movement_segs
            if s not in movement_query_segs and NUMBER_PATTERN.search(s.text or "")
        ]
        if movement_segs:
            if movement_answer_segs or any(NUMBER_PATTERN.search(s.text or "") for s in movement_segs):
                movement_status = ChecklistStatus.COVERED_AND_ANSWERED
                ans = (movement_answer_segs or movement_segs)[-1]
                movement_evidence = _fmt(ans)
            else:
                movement_status = ChecklistStatus.DISCUSSED_BUT_INCOMPLETE
                movement_evidence = _fmt(movement_segs[0])

        demand_status: Optional[ChecklistStatus] = None
        demand_evidence: Optional[str] = None
        if demand_driver_segs:
            demand_status = ChecklistStatus.COVERED_AND_ANSWERED
            demand_evidence = _fmt(demand_driver_segs[0])
        elif movement_segs:
            # Asking monthly sales volume probes unit demand partially without customer/seasonal drivers
            demand_status = ChecklistStatus.DISCUSSED_BUT_INCOMPLETE
            demand_seg = movement_query_segs[0] if movement_query_segs else movement_segs[0]
            demand_evidence = _fmt(demand_seg)

        new_stock_intel = list(intelligence.stock_availability)
        if stock_evidence and not new_stock_intel:
            any_uncertain = any(s.is_uncertain for s in (stock_queries[:1] + stock_answers[:1]))
            new_stock_intel.append(
                InsightItem(
                    summary="On-hand SKU stock levels discussed during visit checkup.",
                    information_type=(
                        InformationType.INFERRED if any_uncertain else InformationType.EXPLICITLY_STATED
                    ),
                    evidence=stock_evidence,
                    confidence_note=UNCERTAIN_NOTE if any_uncertain else None,
                )
            )

        new_req_intel = list(intelligence.product_requirements)
        if req_evidence and not new_req_intel:
            any_uncertain = any(s.is_uncertain for s in need_segs[:1])
            new_req_intel.append(
                InsightItem(
                    summary="Specific SKU/pack-size requirements and urgency noted in conversation.",
                    information_type=(
                        InformationType.INFERRED if any_uncertain else InformationType.EXPLICITLY_STATED
                    ),
                    evidence=req_evidence,
                    confidence_note=UNCERTAIN_NOTE if any_uncertain else None,
                )
            )

        new_movement_intel = list(intelligence.product_movement)
        if movement_evidence and not new_movement_intel:
            new_movement_intel.append(
                InsightItem(
                    summary="Monthly product sell-through rate reported by retailer.",
                    information_type=InformationType.EXPLICITLY_STATED,
                    evidence=movement_evidence,
                )
            )

        updated_intelligence = intelligence.model_copy(
            update={
                "stock_availability": new_stock_intel,
                "product_requirements": new_req_intel,
                "product_movement": new_movement_intel,
            }
        )

        stock_matched = stock_queries[:1] + stock_answers[:1]
        req_matched = (pack_sku_segs[:1] + need_segs[:1]) if need_segs else []
        movement_matched = movement_segs
        demand_matched = demand_driver_segs or movement_segs

        updated_assessments: List[GeminiChecklistAssessment] = []
        for item in assessments:
            if item.activity_id == "stock_availability":
                if (
                    item.status in (ChecklistStatus.COVERED_AND_ANSWERED, ChecklistStatus.DISCUSSED_BUT_INCOMPLETE)
                    and not (item.evidence or "").strip()
                    and stock_evidence
                ):
                    updated_assessments.append(item.model_copy(update={"evidence": stock_evidence}))
                    continue
                if _is_upgradable(item, stock_matched) and stock_status and stock_evidence:
                    updated_assessments.append(
                        GeminiChecklistAssessment(
                            activity_id="stock_availability",
                            status=stock_status,
                            internal_substatus=(
                                InternalChecklistSubstatus.COVERED_AND_ANSWERED
                                if stock_status == ChecklistStatus.COVERED_AND_ANSWERED
                                else InternalChecklistSubstatus.DISCUSSED_BUT_INCOMPLETE
                            ),
                            evidence=stock_evidence,
                            rationale="Representative checked on-hand inventory levels and received stock counts in transcript.",
                        )
                    )
                    continue
            if item.activity_id == "product_requirements":
                if (
                    item.status in (ChecklistStatus.COVERED_AND_ANSWERED, ChecklistStatus.DISCUSSED_BUT_INCOMPLETE)
                    and not (item.evidence or "").strip()
                    and req_evidence
                ):
                    updated_assessments.append(item.model_copy(update={"evidence": req_evidence}))
                    continue
                if _is_upgradable(item, req_matched) and req_status and req_evidence:
                    updated_assessments.append(
                        GeminiChecklistAssessment(
                            activity_id="product_requirements",
                            status=req_status,
                            internal_substatus=InternalChecklistSubstatus.COVERED_AND_ANSWERED,
                            evidence=req_evidence,
                            rationale="Representative checked specific product variants/pack sizes and captured retailer SKU needs.",
                        )
                    )
                    continue
            if item.activity_id == "product_movement":
                if (
                    item.status in (ChecklistStatus.COVERED_AND_ANSWERED, ChecklistStatus.DISCUSSED_BUT_INCOMPLETE)
                    and not (item.evidence or "").strip()
                    and movement_evidence
                ):
                    updated_assessments.append(item.model_copy(update={"evidence": movement_evidence}))
                    continue
                if _is_upgradable(item, movement_matched) and movement_status and movement_evidence:
                    updated_assessments.append(
                        GeminiChecklistAssessment(
                            activity_id="product_movement",
                            status=movement_status,
                            internal_substatus=(
                                InternalChecklistSubstatus.COVERED_AND_ANSWERED
                                if movement_status == ChecklistStatus.COVERED_AND_ANSWERED
                                else InternalChecklistSubstatus.DISCUSSED_BUT_INCOMPLETE
                            ),
                            evidence=movement_evidence,
                            rationale="Sell-through velocity / monthly unit volume was asked and answered in transcript.",
                        )
                    )
                    continue
            if item.activity_id == "current_demand":
                if (
                    item.status in (ChecklistStatus.COVERED_AND_ANSWERED, ChecklistStatus.DISCUSSED_BUT_INCOMPLETE)
                    and not (item.evidence or "").strip()
                    and demand_evidence
                ):
                    updated_assessments.append(item.model_copy(update={"evidence": demand_evidence}))
                    continue
                if _is_upgradable(item, demand_matched) and demand_status and demand_evidence:
                    updated_assessments.append(
                        GeminiChecklistAssessment(
                            activity_id="current_demand",
                            status=demand_status,
                            internal_substatus=(
                                InternalChecklistSubstatus.COVERED_AND_ANSWERED
                                if demand_status == ChecklistStatus.COVERED_AND_ANSWERED
                                else InternalChecklistSubstatus.DISCUSSED_BUT_INCOMPLETE
                            ),
                            evidence=demand_evidence,
                            rationale=(
                                "Customer/patient demand drivers were explored in transcript."
                                if demand_status == ChecklistStatus.COVERED_AND_ANSWERED
                                else "Monthly unit sales volume was queried, though underlying patient or seasonal demand drivers were not explored."
                            ),
                        )
                    )
                    continue
            # Prevent bulk INSUFFICIENT_EVIDENCE / NA collapse on clearly intelligible transcripts
            if (
                call_is_clear
                and na_count >= 6
                and item.status == ChecklistStatus.NOT_APPLICABLE_OR_INSUFFICIENT_EVIDENCE
            ):
                if item.activity_id == "objections" and not has_objection_cues:
                    updated_assessments.append(
                        GeminiChecklistAssessment(
                            activity_id="objections",
                            status=ChecklistStatus.NOT_APPLICABLE_OR_INSUFFICIENT_EVIDENCE,
                            internal_substatus=InternalChecklistSubstatus.NOT_APPLICABLE,
                            evidence=None,
                            rationale="No retailer objections or barriers were raised during this visit.",
                        )
                    )
                    continue
                if item.activity_id != "objections":
                    updated_assessments.append(
                        GeminiChecklistAssessment(
                            activity_id=item.activity_id,
                            status=ChecklistStatus.MISSED,
                            internal_substatus=InternalChecklistSubstatus.MISSED,
                            evidence=None,
                            rationale="Expected sales checklist activity was not discussed during this intelligible call.",
                        )
                    )
                    continue

            # Synchronize remaining checklist items with extracted conversation_intelligence if marked MISSED
            intel_map = {
                "business_performance": intelligence.business_performance,
                "competitor_activity": intelligence.competitor_activity,
                "pricing_concerns": intelligence.pricing_concerns,
                "promotional_schemes": intelligence.promotional_schemes,
            }
            if (
                item.activity_id in intel_map
                and item.status == ChecklistStatus.MISSED
                and intel_map[item.activity_id]
            ):
                intel_item = intel_map[item.activity_id][0]
                if intel_item.evidence:
                    updated_assessments.append(
                        GeminiChecklistAssessment(
                            activity_id=item.activity_id,
                            status=ChecklistStatus.COVERED_AND_ANSWERED,
                            internal_substatus=InternalChecklistSubstatus.COVERED_AND_ANSWERED,
                            evidence=intel_item.evidence,
                            rationale=intel_item.summary,
                        )
                    )
                    continue
            if (
                item.activity_id == "objections"
                and intelligence.retailer_objections
                and item.status != ChecklistStatus.COVERED_AND_ANSWERED
                and intelligence.retailer_objections[0].evidence
            ):
                obj_item = intelligence.retailer_objections[0]
                updated_assessments.append(
                    GeminiChecklistAssessment(
                        activity_id="objections",
                        status=ChecklistStatus.DISCUSSED_BUT_INCOMPLETE,
                        internal_substatus=InternalChecklistSubstatus.DISCUSSED_BUT_INCOMPLETE,
                        evidence=obj_item.evidence,
                        rationale=obj_item.summary,
                    )
                )
                continue
            updated_assessments.append(item)

        return updated_intelligence, updated_assessments

    @staticmethod
    def _normalize_assessments(
        assessments: List[GeminiChecklistAssessment],
        checklist_activities: List[Dict[str, Any]],
        *,
        transcript: Optional[TranscriptData] = None,
    ) -> List[GeminiChecklistAssessment]:
        def _canon(value: str) -> str:
            return re.sub(r"[^a-z0-9]+", "", (value or "").lower())

        alias_to_canonical: Dict[str, str] = {}
        shorthand_aliases = {
            "business": "business_performance",
            "businessperformance": "business_performance",
            "demand": "current_demand",
            "currentdemand": "current_demand",
            "stock": "stock_availability",
            "stockavailability": "stock_availability",
            "competitor": "competitor_activity",
            "competitors": "competitor_activity",
            "competitoractivity": "competitor_activity",
            "pricing": "pricing_concerns",
            "price": "pricing_concerns",
            "pricingconcerns": "pricing_concerns",
            "requirements": "product_requirements",
            "productrequirements": "product_requirements",
            "productdemand": "product_requirements",
            "schemes": "promotional_schemes",
            "promotions": "promotional_schemes",
            "promotionalschemes": "promotional_schemes",
            "movement": "product_movement",
            "productmovement": "product_movement",
            "objection": "objections",
            "objections": "objections",
            "order": "order_replenishment_opportunities",
            "replenishment": "order_replenishment_opportunities",
            "orderreplenishment": "order_replenishment_opportunities",
            "orderopportunities": "order_replenishment_opportunities",
            "orderreplenishmentopportunities": "order_replenishment_opportunities",
        }
        valid_ids = {act["id"] for act in checklist_activities}
        for alias, target_id in shorthand_aliases.items():
            if target_id in valid_ids:
                alias_to_canonical[alias] = target_id

        for act in checklist_activities:
            act_id = act["id"]
            alias_to_canonical[act_id] = act_id
            alias_to_canonical[_canon(act_id)] = act_id
            alias_to_canonical[_canon(act.get("name", ""))] = act_id
            if act.get("order") is not None:
                alias_to_canonical[str(act["order"])] = act_id

        by_id: Dict[str, GeminiChecklistAssessment] = {}
        for item in assessments:
            raw_id = (item.activity_id or "").strip()
            canonical = alias_to_canonical.get(raw_id) or alias_to_canonical.get(_canon(raw_id))
            if canonical and canonical not in by_id:
                by_id[canonical] = item

        transcript_is_intelligible = bool(
            transcript
            and any(
                seg.text and "[inaudible]" not in seg.text.lower()
                for seg in transcript.segments
            )
        )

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
            elif transcript_is_intelligible:
                if activity_id == "objections":
                    normalized.append(
                        GeminiChecklistAssessment(
                            activity_id=activity_id,
                            status=ChecklistStatus.NOT_APPLICABLE_OR_INSUFFICIENT_EVIDENCE,
                            internal_substatus=InternalChecklistSubstatus.NOT_APPLICABLE,
                            evidence=None,
                            rationale="No retailer objections raised during this visit.",
                        )
                    )
                else:
                    normalized.append(
                        GeminiChecklistAssessment(
                            activity_id=activity_id,
                            status=ChecklistStatus.MISSED,
                            internal_substatus=InternalChecklistSubstatus.MISSED,
                            evidence=None,
                            rationale="Expected sales activity was omitted during the visit conversation.",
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
