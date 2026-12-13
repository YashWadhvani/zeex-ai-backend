"""Gemini structured conversation intelligence, speaker attribution, and checklist evidence extraction."""

from typing import Any, Dict, List, Optional, Tuple

from app.core.prompts import build_conversation_analysis_prompt
from app.models.schemas import (
    ChecklistStatus,
    GeminiChecklistAssessment,
    GeminiConversationAnalysisResponse,
    InternalChecklistSubstatus,
    SegmentSpeakerAttribution,
    SpeakerRole,
    TranscriptData,
    TranscriptSegment,
)
from app.services.gemini_client import GeminiClientWrapper


class AIAnalysisService:
    """Analyzes transcripts via Gemini for speaker roles, 14 intelligence areas, and checklist classifications."""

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
    ) -> Tuple[GeminiConversationAnalysisResponse, Dict[str, Any]]:
        """Analyze transcript and return (analysis_response, gemini_usage_meta)."""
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
        )

        raw_result, usage_meta = self.gemini_client.generate_structured_with_meta(
            contents=prompt,
            response_schema=GeminiConversationAnalysisResponse,
            temperature=0.1,
        )

        normalized_assessments = self._normalize_assessments(
            raw_result.checklist_assessments,
            checklist_activities,
        )
        return (
            GeminiConversationAnalysisResponse(
                speaker_attributions=raw_result.speaker_attributions,
                conversation_intelligence=raw_result.conversation_intelligence,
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
