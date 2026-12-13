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
Analyze the visit transcript below (`dialogue_lines` formatted as `[segment_index] MM:SS-MM:SS | text`, plus optional `[UNCERTAIN: ...]` tags) and produce:
(A) Speaker attributions (speaker_attributions) for each segment_index where conversational context clearly distinguishes the sales representative vs the retailer/pharmacist.
(B) Structured conversation intelligence across all 14 business dimensions.
(C) Evidence-backed classification for each of the 10 configurable sales checklist activities.{coaching_section}

STRICT ACCURACY & EPISTEMIC RULES:
1. Base every finding strictly on the provided transcript. Do NOT invent or silently rewrite words, product names, quantities, brands, timestamps, or commitments.
2. UNCERTAIN SEGMENTS & QUANTITIES:
   - Segments tagged `[UNCERTAIN: ...]` have low STT confidence or unclear speech.
   - NEVER present uncertain product names or numerical quantities from `[UNCERTAIN: ...]` segments as verified facts.
   - If you extract an insight touching an uncertain segment, you MUST set `information_type="inferred"` and state the uncertainty in `confidence_note` (e.g. "Extracted from low-confidence transcript segment; verify quantity/product in audio").
   - Unflagged segments have acceptable STT confidence and SHOULD be used directly for checklist evaluation and intelligence extraction.
3. Speaker attribution & addressee continuity rules:
   - Assign "representative" when the segment reflects the field sales rep (greeting by retailer name, mentioning store route/schedule, initiating stock checkups, asking SKU/volume questions, confirming app order entry, closing thanks to the retailer).
   - Assign "retailer" when the segment reflects the store owner/pharmacist/buyer (greeting by rep name, reporting on-hand shelf stock, stating monthly units sold, requesting stock/urgent delivery, thanking the rep by name).
   - Maintain ADDRESSEE CONTINUITY: whoever addresses Name A at open ("Hi <NameA>") and close ("Thank you, <NameA>") is the SAME speaker; determine whether <NameA> is the retailer or rep from who runs the checkup vs reports stock/places requests.
   - If speaker identity is genuinely ambiguous (e.g. bare "Okay" or "Thank you"), assign "unknown".
4. Explicitly distinguish between:
   - "explicitly_stated": directly stated in a non-uncertain transcript segment with a verbatim quote anchored to transcript text/timestamp.
   - "inferred": a cautious analytical inference drawn from explicit cues or uncertain segments (must cite the cue in evidence and explain why in confidence_note).
5. If a topic or category has no evidence in the transcript, return an empty list — NEVER fabricate entries.
6. SPECIFIC INTELLIGENCE EXTRACTION RULES:
   - `stock_availability`: Extract every SKU stock check and reported on-hand quantity (strips, bottles, boxes, pack sizes).
   - `product_requirements`: Extract every product/pack size requirement, shortage, or delivery urgency requested by the retailer or probed across SKUs (e.g. 55 ml vs 35 ml, 500 vs 650, pain spray needed this week).
   - `order_replenishment_opportunities` & `commitments`: Any proposal or agreement to send/supply/order stock (e.g., "send me 10 more of 50 ml", "add 10 bottles", "send two boxes of 30g", "order that in the app") AND any delivery/dispatch timeline (e.g., "tomorrow morning", "this week") MUST be extracted in `order_replenishment_opportunities` and `commitments`.
   - `current_demand` vs `product_movement`:
     * `current_demand` = customer/patient demand, prescription velocity, seasonal pull, or monthly sales demand outlook.
     * `product_movement` = actual sell-through rate, monthly unit sales (e.g. "120 pieces a month"), fast/slow-moving SKUs, or repeat orders.
7. STRICT CHECKLIST CLASSIFICATION RULES (evaluate ALL 10 by exact activity_id using EVERY relevant line of dialogue):
   Set `status` to EXACTLY one of:
   - "COVERED_AND_ANSWERED": The activity was actively asked/explored/confirmed and yielded a clear answer, product/pack detail, count, or concrete commitment.
     * `stock_availability`: asking which SKUs are in stock / how many units remain and receiving stock counts IS COVERED_AND_ANSWERED.
     * `product_requirements`: checking multiple products/pack sizes/strengths and capturing needed SKUs/sizes/urgency IS COVERED_AND_ANSWERED.
     * `product_movement`: asking sell-through rate / how many units sell per month and receiving a number IS COVERED_AND_ANSWERED.
     * `current_demand`: COVERED_AND_ANSWERED when patient/customer/prescription/seasonal demand drivers are explored and answered; if only monthly unit sales count was asked/answered without patient/seasonal demand drivers, classify as DISCUSSED_BUT_INCOMPLETE (never MISSED!).
     * `business_performance`: COVERED_AND_ANSWERED when overall store performance, footfall, revenue, or overall category sales trends are asked and answered; if only single-SKU monthly volume was discussed without overall business health, classify as DISCUSSED_BUT_INCOMPLETE or MISSED accordingly.
     * `order_replenishment_opportunities`: an explicit restock quantity proposal/capture with a confirmation or delivery timeline (e.g. two boxes of 30g tomorrow morning, or adding 10 bottles in the app) IS COVERED_AND_ANSWERED (or DISCUSSED_BUT_INCOMPLETE if proposed without confirmation).
     * `promotional_schemes`: ONLY mark COVERED_AND_ANSWERED if the representative actually communicated/explained a specific active scheme or offer. Merely asking whether a scheme exists without communicating an actual scheme is DISCUSSED_BUT_INCOMPLETE (or MISSED), NEVER COVERED_AND_ANSWERED.
   - "DISCUSSED_BUT_INCOMPLETE": Touched on partially or indirectly (e.g. unit volume asked without customer demand drivers; scheme asked about without communicating an offer; retailer raised a need without full rep follow-up).
   - "MISSED": An expected sales activity that was genuinely omitted / not discussed during an otherwise intelligible call. NEVER mark an activity MISSED if the transcript contains a question or discussion on it; conversely, NEVER mark an omitted expected activity as NOT_APPLICABLE or INSUFFICIENT_EVIDENCE merely because it was not discussed.
   - "NOT_APPLICABLE_OR_INSUFFICIENT_EVIDENCE": Use ONLY when:
     * (`internal_substatus="NOT_APPLICABLE"`): the activity genuinely does not apply to this visit (specifically `objections` when the retailer raised no objections or barriers), OR
     * (`internal_substatus="INSUFFICIENT_EVIDENCE"`): the audio itself is cut off or `[inaudible]` across the call. When the transcript has clear intelligible dialogue, NEVER stamp all items as INSUFFICIENT_EVIDENCE!
   REQUIRED OUTPUT RULE FOR `checklist_assessments`:
   - You MUST return ALL 10 objects in `checklist_assessments`, each using the EXACT snake_case `activity_id` from `CHECKLIST ACTIVITIES TO EVALUATE`:
     `business_performance`, `current_demand`, `stock_availability`, `competitor_activity`, `pricing_concerns`, `product_requirements`, `promotional_schemes`, `product_movement`, `objections`, `order_replenishment_opportunities`.
   Always populate `internal_substatus` with one of: "COVERED_AND_ANSWERED", "DISCUSSED_BUT_INCOMPLETE", "MISSED", "NOT_APPLICABLE", "INSUFFICIENT_EVIDENCE".
8. EVIDENCE & NO-DUPLICATION RULES:
   - Provide a direct supporting transcript quote (with `[MM:SS]` timestamp) for EVERY COVERED_AND_ANSWERED or DISCUSSED_BUT_INCOMPLETE classification.
   - Prefer distinct supporting quotes across different activities when separate turns exist (for example, cite the question line for `current_demand` vs the sell-through figure line for `product_movement`).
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
