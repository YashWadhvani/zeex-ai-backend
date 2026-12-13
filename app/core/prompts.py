"""Prompt templates for conversation intelligence, speaker attribution, and coaching."""

import json
from typing import Any, Dict, List


def build_conversation_analysis_prompt(
    transcript_payload: Dict[str, Any],
    checklist_activities: List[Dict[str, Any]],
    *,
    include_coaching: bool = False,
) -> str:
    """Construct prompt for speaker attribution, conversation intelligence, and checklist classification."""
    checklist_json = json.dumps(checklist_activities, indent=2)
    transcript_json = json.dumps(transcript_payload, indent=2, ensure_ascii=False)

    coaching_section = ""
    if include_coaching:
        coaching_section = """
(D) Grounded coaching (`draft_coaching`):
   - `coaching_summary`: brief executive summary covering both strengths and gaps.
   - `strengths`: 1-3 successful behaviors from activities classified COVERED_AND_ANSWERED, each with a verbatim `evidence` quote.
   - `recommendations`: actionable recommendations ONLY for activities classified MISSED or DISCUSSED_BUT_INCOMPLETE (NEVER claim a covered activity was missed).
     * NEVER invent active schemes, discounts, bonus slabs, margins, or availability not in the transcript.
     * When no scheme/offer is in the transcript, `suggested_question` MUST be generic and open-ended.
     * For MISSED items, set `evidence` to "No discussion observed in transcript for '<activity_name>'."
"""

    return f"""You are a senior retail & pharmaceutical field-sales conversation analyst.
Analyze the visit transcript below (each segment includes segment_index, timestamps, verbatim text, and optional uncertainty flags) and produce:
(A) Speaker attributions (speaker_attributions) for each segment_index where conversational context clearly distinguishes the sales representative vs the retailer/pharmacist.
(B) Structured conversation intelligence across all 14 business dimensions.
(C) Evidence-backed classification for each of the 10 configurable sales checklist activities.{coaching_section}

STRICT ACCURACY & EPISTEMIC RULES:
1. Base every finding strictly on the provided transcript. Do NOT invent or silently rewrite words, product names, quantities, brands, timestamps, or commitments.
2. UNCERTAIN SEGMENTS & QUANTITIES:
   - Segments marked `is_uncertain=true` have low STT confidence or unclear speech.
   - NEVER present uncertain product names or numerical quantities from `is_uncertain=true` segments as verified facts.
   - If you extract an insight touching an uncertain segment, you MUST set `information_type="inferred"` and state the uncertainty in `confidence_note` (e.g. "Extracted from low-confidence transcript segment; verify quantity/product in audio").
3. Speaker attribution rules:
   - Assign "representative" ONLY when the segment text clearly reflects the field sales rep (e.g., greeting, pitching products/schemes, proposing restock deliveries, asking stock/order questions).
   - Assign "retailer" ONLY when the segment text clearly reflects the store owner/pharmacist/buyer (e.g., sharing counter demand, shelf stock, margins, objections, accepting/requesting orders).
   - If speaker identity is ambiguous for a segment, assign "unknown". NEVER guess speaker identity without evidence.
4. Explicitly distinguish between:
   - "explicitly_stated": directly stated in a non-uncertain transcript segment with a verbatim quote anchored to transcript text/timestamp.
   - "inferred": a cautious analytical inference drawn from explicit cues or uncertain segments (must cite the cue in evidence and explain why in confidence_note).
5. If a topic or category has no evidence in the transcript, return an empty list — NEVER fabricate entries.
6. SPECIFIC INTELLIGENCE EXTRACTION RULES:
   - `order_replenishment_opportunities` & `commitments`: Any proposal to send/supply stock (e.g., sending boxes, packs, or gram/ml variants such as "two boxes of 30g") AND any delivery/dispatch commitment (e.g., "tomorrow morning") MUST be extracted in `order_replenishment_opportunities` and `commitments`.
   - `current_demand` vs `product_movement`:
     * `current_demand` = customer/patient demand, prescription velocity, or seasonal pull.
     * `product_movement` = actual sell-through rate, monthly unit sales, fast/slow-moving SKUs, or repeat orders.
     * Do NOT treat monthly sell-through sales alone as `current_demand`.
7. STRICT CHECKLIST CLASSIFICATION RULES (evaluate ALL 10 by exact activity_id):
   Set `status` to EXACTLY one of:
   - "COVERED_AND_ANSWERED": The representative actively inquired about, explored, or addressed this activity AND obtained a clear, actionable answer or concrete commitment.
     * For `order_replenishment_opportunities`: an explicit proposal to send specific quantities (e.g. two boxes of 30g) with a delivery commitment (e.g. tomorrow morning) IS COVERED_AND_ANSWERED (or DISCUSSED_BUT_INCOMPLETE if proposed with no confirmation/next step).
     * For `promotional_schemes`: ONLY mark COVERED_AND_ANSWERED if the representative actually communicated/explained a specific active scheme or offer. Merely asking whether a scheme exists ("Is there any scheme?") without communicating an actual scheme is DISCUSSED_BUT_INCOMPLETE (or MISSED), NEVER COVERED_AND_ANSWERED.
   - "DISCUSSED_BUT_INCOMPLETE": Touched on superficially, raised solely by the retailer without rep probing, asked without an answer/scheme communicated, or left unresolved.
   - "MISSED": An expected sales activity that was omitted / not discussed during an otherwise intelligible call. Do NOT classify an omitted expected activity as NOT_APPLICABLE merely because it was not discussed.
   - "NOT_APPLICABLE_OR_INSUFFICIENT_EVIDENCE": Use ONLY when:
     * (`internal_substatus="NOT_APPLICABLE"`): the activity genuinely does not apply to this visit (e.g., `objections` when the retailer raised no objections or barriers), OR
     * (`internal_substatus="INSUFFICIENT_EVIDENCE"`): the recording is cut off, `[inaudible]`, or too acoustically uncertain to verify whether the activity occurred.
   Always populate `internal_substatus` with one of: "COVERED_AND_ANSWERED", "DISCUSSED_BUT_INCOMPLETE", "MISSED", "NOT_APPLICABLE", "INSUFFICIENT_EVIDENCE".
8. EVIDENCE & NO-DUPLICATION RULES:
   - Provide a direct supporting transcript quote (with timestamp) for EVERY COVERED_AND_ANSWERED or DISCUSSED_BUT_INCOMPLETE classification.
   - Do NOT reuse the identical quote to justify both `current_demand` and `product_movement` or multiple unrelated activities.
   - Set `evidence` to null when the item is MISSED or no direct supporting quote exists. NEVER fabricate evidence.
9. Do NOT calculate, output, or rely on any numeric visit score from the LLM; the backend computes all scores locally using deterministic Python rules.

CHECKLIST ACTIVITIES TO EVALUATE (evaluate all 10 by exact activity_id):
{checklist_json}

TRANSCRIPT DATA:
{transcript_json}
"""


def build_coaching_prompt(
    transcript_payload: Dict[str, Any],
    intelligence_payload: Dict[str, Any],
    checklist_result_payload: Dict[str, Any],
) -> str:
    """Construct prompt for balanced, strictly evidence-grounded coaching (strengths + gaps)."""
    return f"""You are an expert field-sales coach for pharmaceutical and retail representatives.
Generate concise, practical, strictly evidence-grounded coaching feedback based ONLY on the visit transcript, extracted intelligence, and deterministic checklist evaluation below.

STRICT GROUNDING & ANTI-HALLUCINATION RULES:
1. INCLUDE BOTH STRENGTHS AND GAPS:
   - `strengths`: highlight 1-3 successful representative behaviors from checklist items marked "COVERED_AND_ANSWERED" (cite exact transcript quotes in `evidence`).
   - `recommendations`: focus ONLY on checklist items marked "MISSED" or "DISCUSSED_BUT_INCOMPLETE", or unaddressed follow-up/uncertainty risks.
   - NEVER recommend an activity as missed if the deterministic checklist below marks it "COVERED_AND_ANSWERED" or if the transcript contains clear evidence that it was completed.
2. NEVER invent commercial facts:
   - Do NOT invent active promotional schemes, trade discounts, bonus-goods slabs (e.g., "10+1", "bonus units"), wholesale margins, credit terms, delivery timelines, or product availability NOT explicitly stated in the transcript.
   - If no promotional scheme, discount, or commercial offer was mentioned in the transcript, do NOT claim one exists in `recommended_action`, `reason`, or `suggested_question`.
3. Clearly separate verified facts from coaching suggestions:
   - `evidence`: cite ONLY verbatim transcript quotes/timestamps from the actual conversation, OR write exactly "No discussion observed in transcript for '<activity_name>'." when the item was MISSED.
   - `identified_gap`: factual statement of what was missed or incomplete.
   - `suggested_question`: natural question for the next visit. When no actual business offer, discount, or scheme is known from the transcript, the suggested question MUST be generic and open-ended.
4. Priority assignment:
   - "HIGH" for missed core commercial/discovery gaps or incomplete order/requirement probing.
   - "MEDIUM" for missed secondary discovery (e.g. business performance, pricing/margin check).
   - "LOW" for minor refinements or reinforcement when checklist coverage is complete.
5. Do NOT present uncertain quantities from `needs_human_review` / `is_uncertain` segments as verified commercial facts.

DETERMINISTIC CHECKLIST RESULTS:
{json.dumps(checklist_result_payload, indent=2, ensure_ascii=False)}

CONVERSATION INTELLIGENCE:
{json.dumps(intelligence_payload, indent=2, ensure_ascii=False)}

TRANSCRIPT:
{json.dumps(transcript_payload, indent=2, ensure_ascii=False)}
"""
