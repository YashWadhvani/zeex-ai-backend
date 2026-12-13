"""Shared Google GenAI SDK client and structured output helper with 404 model discovery."""


import hashlib
import json
import logging
import re
import time
from typing import Any, Dict, List, Optional, Tuple, Type, TypeVar

from google import genai
from google.genai.errors import APIError
from groq import APIConnectionError, APIStatusError, AuthenticationError, Groq, RateLimitError
from pydantic import BaseModel, ValidationError

from app.core.config import Settings, get_settings
from app.core.exceptions import AIServiceError, ConfigurationError

logger = logging.getLogger(__name__)

SchemaT = TypeVar("SchemaT", bound=BaseModel)

EXCLUDED_MODEL_TOKENS = (
    "embedding",
    "imagen",
    "veo",
    "tts",
    "robotics",
    "computer-use",
    "native-audio",
    "live",
    "deep-research",
    "aqa",
    "bisociate",
    "gemma",
)

# Cache resolved fallback models per (configured_model, api_key_digest)
_resolved_model_cache: Dict[Tuple[str, str], str] = {}
_resolved_groq_model_cache: Dict[Tuple[str, str], str] = {}


def _is_not_found_error(exc: APIError) -> bool:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code == 404:
        return True
    msg = str(exc).upper()
    return "404" in msg or "NOT_FOUND" in msg


def _is_transient_error(exc: APIError) -> bool:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code in (429, 500, 502, 503, 504):
        return True
    msg = str(exc).upper()
    return any(
        tok in msg
        for tok in (
            "503",
            "504",
            "UNAVAILABLE",
            "DEADLINE",
            "TIMEOUT",
            "429",
            "RESOURCE_EXHAUSTED",
        )
    )


def _build_model_config(base_config: dict[str, Any], model_name: str) -> dict[str, Any]:
    """Attach low-latency thinking_config and bounded HTTP timeout for the target Gemini model."""
    cfg = dict(base_config)
    cfg["http_options"] = {"timeout": 25_000}
    lower = model_name.lower()

    if any(tok in lower for tok in ("gemini-3", "gemini-4")):
        cfg["thinking_config"] = {
            "thinking_level": "minimal" if "flash" in lower else "low"
        }
    elif "gemini-2.5" in lower:
        cfg["thinking_config"] = {"thinking_budget": 0 if "flash" in lower else 256}
    return cfg


def _extract_version_tuple(model_name: str) -> Tuple[int, ...]:
    nums = [int(n) for n in re.findall(r"\d+", model_name)]
    return tuple(nums[:3]) if nums else (0,)


def _rank_candidate_model(name: str) -> Tuple[int, Tuple[int, ...], int]:
    """Rank active Gemini models preferring stable Flash -> Preview Flash -> Pro."""
    lower = name.lower()
    is_flash = "flash" in lower
    is_pro = "pro" in lower
    is_lite = "lite" in lower
    is_preview = any(tok in lower for tok in ("preview", "exp", "experimental"))
    is_dated = bool(re.search(r"-\d{2}-\d{2}|-\d{3}$", lower))

    if is_flash and not is_lite and not is_preview and not is_dated:
        tier = 4
    elif is_flash and not is_lite:
        tier = 3
    elif is_flash:
        tier = 2
    elif is_pro and not is_preview:
        tier = 1
    else:
        tier = 0

    return (tier, _extract_version_tuple(lower), 0 if is_dated else 1)


def _select_diverse_candidates(
    ranked_candidates: List[str],
    *,
    exclude_model: str,
    limit: int = 4,
) -> List[str]:
    """Pick top candidates across distinct tiers (Flash, Flash-Lite, Pro) so 503 failover spans capacity pools."""
    filtered = [m for m in ranked_candidates if m != exclude_model]
    if len(filtered) <= limit:
        return filtered

    selected: List[str] = []
    buckets: Dict[str, List[str]] = {
        "flash": [],
        "lite": [],
        "pro": [],
        "other": [],
    }
    for m in filtered:
        low = m.lower()
        if "lite" in low:
            buckets["lite"].append(m)
        elif "flash" in low:
            buckets["flash"].append(m)
        elif "pro" in low:
            buckets["pro"].append(m)
        else:
            buckets["other"].append(m)

    # Round-robin across buckets so we try flash, flash-lite, pro, and older generations
    while len(selected) < limit and any(buckets.values()):
        for key in ("flash", "lite", "pro", "other"):
            if buckets[key] and len(selected) < limit:
                selected.append(buckets[key].pop(0))

    return selected


def _compact_json_schema(node: Any) -> Any:
    """Recursively strip verbose title/description keys from Pydantic JSON schemas to save LLM tokens."""
    if isinstance(node, dict):
        return {
            k: _compact_json_schema(v)
            for k, v in node.items()
            if k not in ("title", "description")
        }
    if isinstance(node, list):
        return [_compact_json_schema(item) for item in node]
    return node


def _extract_json_payload(raw_text: str) -> str:
    """Extract clean JSON object from raw LLM output, stripping markdown code fences if present."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        cleaned = cleaned.strip()
    if not cleaned.startswith("{"):
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return cleaned


def _build_json_mode_contents(
    contents: List[Any] | str,
    response_schema: Type[BaseModel],
) -> List[Any] | str:
    compact_schema = _compact_json_schema(response_schema.model_json_schema())
    schema_hint = (
        "\n\nReturn ONLY valid JSON conforming strictly to this JSON Schema:\n"
        + json.dumps(compact_schema, separators=(",", ":"))
    )
    if isinstance(contents, str):
        return contents + schema_hint
    return [*contents, schema_hint]


class GeminiClientWrapper:
    """Thin wrapper around the official google-genai SDK for structured responses."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def _get_client(self) -> genai.Client:
        if not self.settings.is_gemini_configured:
            raise ConfigurationError(
                "GEMINI_API_KEY is not configured. Set a valid key in .env to run AI analysis."
            )
        return genai.Client(api_key=self.settings.gemini_api_key)

    def _cache_key(self) -> Tuple[str, str]:
        digest = hashlib.sha256(self.settings.gemini_api_key.encode("utf-8")).hexdigest()[:12]
        return (self.settings.gemini_model, digest)

    def _discover_active_models(self, client: genai.Client) -> List[str]:
        """List active Gemini models supporting generateContent for the current API key."""
        candidates: List[str] = []
        try:
            for model in client.models.list():
                raw_name = getattr(model, "name", "") or ""
                short_name = raw_name.removeprefix("models/")
                lower = short_name.lower()

                if not lower.startswith("gemini"):
                    continue
                if any(tok in lower for tok in EXCLUDED_MODEL_TOKENS):
                    continue

                actions = (
                    getattr(model, "supported_actions", None)
                    or getattr(model, "supported_generation_methods", None)
                )
                if actions and "generateContent" not in actions:
                    continue

                candidates.append(short_name)
        except Exception:
            logger.warning("Failed to list available Gemini models during 404 fallback.")
            return []

        candidates.sort(key=_rank_candidate_model, reverse=True)
        return candidates

    def generate_structured(
        self,
        *,
        contents: List[Any] | str,
        response_schema: Type[SchemaT],
        system_instruction: str | None = None,
        temperature: float = 0.1,
    ) -> SchemaT:
        """Call Gemini generate_content and validate the structured JSON into response_schema."""
        parsed_model, _ = self.generate_structured_with_meta(
            contents=contents,
            response_schema=response_schema,
            system_instruction=system_instruction,
            temperature=temperature,
        )
        return parsed_model

    def generate_structured_with_meta(
        self,
        *,
        contents: List[Any] | str,
        response_schema: Type[SchemaT],
        system_instruction: str | None = None,
        temperature: float = 0.1,
    ) -> Tuple[SchemaT, Dict[str, Any]]:
        """Generate structured JSON via Gemini, Groq, or automatic Gemini -> Groq failover."""
        provider = self.settings.llm_provider

        if provider == "groq":
            return self._generate_with_groq(
                contents=contents,
                response_schema=response_schema,
                system_instruction=system_instruction,
                temperature=temperature,
            )

        if provider == "gemini":
            try:
                return self._generate_with_gemini(
                    contents=contents,
                    response_schema=response_schema,
                    system_instruction=system_instruction,
                    temperature=temperature,
                )
            except (AIServiceError, ConfigurationError) as exc:
                if self.settings.is_groq_configured:
                    logger.warning(
                        "Gemini failed in 'gemini' mode (%s); falling back to Groq LLM '%s'.",
                        getattr(exc, "error_code", type(exc).__name__),
                        self.settings.groq_llm_model,
                    )
                    return self._generate_with_groq(
                        contents=contents,
                        response_schema=response_schema,
                        system_instruction=system_instruction,
                        temperature=temperature,
                    )
                raise

        # "auto" mode: prefer Gemini when configured, fail over to Groq on outage/error
        if self.settings.is_gemini_configured:
            try:
                return self._generate_with_gemini(
                    contents=contents,
                    response_schema=response_schema,
                    system_instruction=system_instruction,
                    temperature=temperature,
                )
            except (AIServiceError, ConfigurationError) as exc:
                if self.settings.is_groq_configured:
                    logger.warning(
                        "Gemini failed (%s); failing over to Groq LLM '%s'.",
                        getattr(exc, "error_code", type(exc).__name__),
                        self.settings.groq_llm_model,
                    )
                    return self._generate_with_groq(
                        contents=contents,
                        response_schema=response_schema,
                        system_instruction=system_instruction,
                        temperature=temperature,
                    )
                raise

        if self.settings.is_groq_configured:
            return self._generate_with_groq(
                contents=contents,
                response_schema=response_schema,
                system_instruction=system_instruction,
                temperature=temperature,
            )

        raise ConfigurationError(
            "GEMINI_API_KEY is not configured. Set GEMINI_API_KEY or GROQ_API_KEY in .env to run AI analysis."
        )

    def _generate_with_gemini(
        self,
        *,
        contents: List[Any] | str,
        response_schema: Type[SchemaT],
        system_instruction: str | None = None,
        temperature: float = 0.1,
    ) -> Tuple[SchemaT, Dict[str, Any]]:
        """Call Gemini generate_content and return (validated_model, usage_meta)."""
        client = self._get_client()
        config: dict[str, Any] = {
            "response_mime_type": "application/json",
            "response_schema": response_schema,
            "temperature": temperature,
        }
        if system_instruction:
            config["system_instruction"] = system_instruction

        cache_key = self._cache_key()
        active_model = _resolved_model_cache.get(cache_key, self.settings.gemini_model)

        response = None
        used_model = active_model
        try:
            response = self._call_with_transient_retry(
                client=client,
                model=active_model,
                contents=contents,
                config=config,
            )
        except APIError as exc:
            is_404 = _is_not_found_error(exc)
            is_transient = _is_transient_error(exc)

            if is_404 or is_transient:
                reason_label = "404 Not Found" if is_404 else "transient capacity/timeout error"
                logger.warning(
                    "Gemini model '%s' failed with %s. Trying discovered active models...",
                    active_model,
                    reason_label,
                )
                # If Groq fallback is configured, bound Gemini failover retries so requests don't time out
                gemini_candidate_limit = 1 if self.settings.is_groq_configured else 4
                candidates = _select_diverse_candidates(
                    self._discover_active_models(client),
                    exclude_model=active_model,
                    limit=gemini_candidate_limit,
                )
                logger.info("Failover candidates selected: %s", candidates)
                last_exc: Exception = exc
                for candidate in candidates:
                    try:
                        logger.info("Failing over Gemini request to model '%s'", candidate)
                        response = self._call_with_transient_retry(
                            client=client,
                            model=candidate,
                            contents=contents,
                            config=config,
                            max_retries=0,
                        )
                        used_model = candidate
                        if is_404 or active_model in _resolved_model_cache.values():
                            _resolved_model_cache[cache_key] = candidate
                        logger.info(
                            "Gemini failover succeeded using model '%s'.",
                            candidate,
                        )
                        break
                    except APIError as retry_exc:
                        retry_status = getattr(retry_exc, "code", None) or getattr(retry_exc, "status_code", "unknown")
                        logger.warning(
                            "Failover model '%s' failed (status=%s).",
                            candidate,
                            retry_status,
                        )
                        last_exc = retry_exc
                        continue

                # If constrained-decoding response_schema hit 503/504 across models,
                # try plain JSON mode once (skip when Groq fallback is available to stay fast).
                if response is None and is_transient and not self.settings.is_groq_configured:
                    json_only_config = {
                        k: v for k, v in config.items() if k != "response_schema"
                    }
                    json_contents = _build_json_mode_contents(contents, response_schema)
                    for json_model in [active_model, *candidates[:2]]:
                        try:
                            logger.info(
                                "Retrying '%s' in plain JSON mode without response_schema...",
                                json_model,
                            )
                            response = self._call_with_transient_retry(
                                client=client,
                                model=json_model,
                                contents=json_contents,
                                config=json_only_config,
                                max_retries=0,
                            )
                            used_model = json_model
                            logger.info("Plain JSON mode succeeded on '%s'.", json_model)
                            break
                        except APIError as json_exc:
                            last_exc = json_exc
                            continue

                if response is None:
                    status_val = getattr(last_exc, "code", None) or getattr(last_exc, "status_code", None)
                    hint = (
                        f" Candidate models tried/available: {', '.join(candidates[:5])}."
                        if candidates
                        else ""
                    )
                    raise AIServiceError(
                        (
                            f"Configured Gemini model '{active_model}' was not found (404).{hint}"
                            if is_404
                            else f"Gemini API request failed on '{active_model}' and fallback models (status={status_val})."
                        ),
                        status_code=502,
                        error_code="GEMINI_MODEL_NOT_FOUND" if is_404 else "GEMINI_API_ERROR",
                        details={
                            "model": active_model,
                            "status_code": status_val,
                            "candidates_tried": candidates,
                        },
                    ) from last_exc
            else:
                status_val = getattr(exc, "code", None) or getattr(exc, "status_code", "unknown")
                logger.warning("Gemini API error: status=%s", status_val)
                raise AIServiceError(
                    "Gemini API request failed while processing the visit.",
                    status_code=502,
                    error_code="GEMINI_API_ERROR",
                    details={"model": active_model, "status_code": status_val},
                ) from exc
        except Exception as exc:
            logger.exception("Unexpected error communicating with Gemini API")
            raise AIServiceError(
                "Unexpected error communicating with the AI service.",
                status_code=502,
                error_code="AI_CLIENT_ERROR",
            ) from exc

        usage_obj = getattr(response, "usage_metadata", None)
        usage_meta = {
            "model_name": used_model,
            "prompt_tokens": int(getattr(usage_obj, "prompt_token_count", 0) or 0)
            if usage_obj is not None
            else 0,
            "output_tokens": int(getattr(usage_obj, "candidates_token_count", 0) or 0)
            if usage_obj is not None
            else 0,
            "total_tokens": int(getattr(usage_obj, "total_token_count", 0) or 0)
            if usage_obj is not None
            else 0,
            "has_usage_metadata": usage_obj is not None,
        }

        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, response_schema):
            return parsed, usage_meta

        raw_text = getattr(response, "text", None)
        if not raw_text:
            raise AIServiceError(
                "AI service returned an empty response.",
                status_code=502,
                error_code="AI_EMPTY_RESPONSE",
            )

        try:
            return response_schema.model_validate_json(raw_text), usage_meta
        except ValidationError as exc:
            logger.warning("Gemini structured output failed schema validation: %s", exc)
            raise AIServiceError(
                "AI response did not match the expected structured format.",
                status_code=502,
                error_code="AI_SCHEMA_VALIDATION_ERROR",
            ) from exc

    @staticmethod
    def _discover_groq_models(groq_client: Groq, primary_model: str) -> List[str]:
        """Return ordered active Groq chat models via models.list()."""
        excluded_tokens = (
            "whisper",
            "guard",
            "tts",
            "orpheus",
            "safeguard",
            "vision",
            "playai",
            "prompt-guard",
        )
        preferred_order = (
            "llama-3.3-70b-versatile",
            "openai/gpt-oss-120b",
            "meta-llama/llama-4-scout-17b-16e-instruct",
            "meta-llama/llama-4-maverick-17b-128e-instruct",
            "qwen/qwen3-32b",
            "openai/gpt-oss-20b",
            "llama-3.1-8b-instant",
        )

        try:
            listed = groq_client.models.list()
            active_ids = []
            for m in getattr(listed, "data", None) or []:
                mid = getattr(m, "id", "") or ""
                low = mid.lower()
                if not mid or any(tok in low for tok in excluded_tokens):
                    continue
                active_ids.append(mid)
            if active_ids:
                ordered = [m for m in preferred_order if m in active_ids and m != primary_model]
                for mid in active_ids:
                    if mid != primary_model and mid not in ordered:
                        ordered.append(mid)
                return ordered[:4]
        except Exception:
            pass
        return []

    def _groq_cache_key(self) -> Tuple[str, str]:
        digest = hashlib.sha256(self.settings.groq_api_key.encode("utf-8")).hexdigest()[:12]
        return (self.settings.groq_llm_model, digest)

    def _call_groq_chat(
        self,
        *,
        groq_client: Groq,
        model_name: str,
        messages: List[Dict[str, str]],
        temperature: float,
    ) -> Any:
        try:
            return groq_client.chat.completions.create(
                model=model_name,
                messages=messages,
                response_format={"type": "json_object"},
                temperature=temperature,
                max_tokens=4096,
                timeout=30.0,
            )
        except APIStatusError as exc:
            status_code = getattr(exc, "status_code", None)
            err_msg = str(exc)[:300]
            if status_code == 400 and "json" in err_msg.lower():
                return groq_client.chat.completions.create(
                    model=model_name,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=4096,
                    timeout=30.0,
                )
            raise

    def _generate_with_groq(
        self,
        *,
        contents: List[Any] | str,
        response_schema: Type[SchemaT],
        system_instruction: str | None = None,
        temperature: float = 0.1,
    ) -> Tuple[SchemaT, Dict[str, Any]]:
        """Call Groq Chat Completions JSON mode and validate against response_schema."""
        if not self.settings.is_groq_configured:
            raise ConfigurationError(
                "GROQ_API_KEY is not configured. Set a valid key in .env to run Groq analysis.",
                error_code="GROQ_NOT_CONFIGURED",
            )

        if isinstance(contents, str):
            user_text = contents
        else:
            user_text = "\n".join(str(part) for part in contents)

        compact_schema = _compact_json_schema(response_schema.model_json_schema())
        top_keys = list(response_schema.model_fields.keys())
        schema_json = json.dumps(compact_schema, separators=(",", ":"))
        sys_parts = []
        if system_instruction:
            sys_parts.append(system_instruction)
        sys_parts.append(
            f"You MUST respond with ONLY a single valid JSON object containing ALL of these exact top-level keys: "
            f"{json.dumps(top_keys)}.\n"
            "Do NOT nest top-level keys inside another object (for example, if 'checklist_assessments' is required, "
            "it MUST be at the top level alongside 'conversation_intelligence', never omitted or nested inside it).\n"
            "Use [] for empty lists and null for unavailable scalar values. Conform strictly to this JSON Schema:\n"
            + schema_json
        )
        messages = [
            {"role": "system", "content": "\n\n".join(sys_parts)},
            {"role": "user", "content": user_text},
        ]

        groq_client = Groq(api_key=self.settings.groq_api_key)
        groq_cache_key = self._groq_cache_key()
        active_model = _resolved_groq_model_cache.get(
            groq_cache_key,
            self.settings.groq_llm_model,
        )

        response = None
        used_model = active_model
        attempted_models = [active_model]
        last_exc: Optional[Exception] = None

        try:
            response = self._call_groq_chat(
                groq_client=groq_client,
                model_name=active_model,
                messages=messages,
                temperature=temperature,
            )
        except AuthenticationError as exc:
            raise AIServiceError(
                "Groq API authentication failed. Please verify GROQ_API_KEY.",
                status_code=502,
                error_code="GROQ_AUTH_ERROR",
            ) from exc
        except APIStatusError as exc:
            status_code = getattr(exc, "status_code", None)
            logger.warning(
                "Groq LLM model '%s' failed (status=%s): %s",
                active_model,
                status_code,
                str(exc)[:300],
            )
            last_exc = exc
            if status_code == 404:
                discovered = self._discover_groq_models(groq_client, active_model)
                logger.info("Discovered active Groq models after 404: %s", discovered)
                for candidate in discovered[:2]:
                    attempted_models.append(candidate)
                    try:
                        response = self._call_groq_chat(
                            groq_client=groq_client,
                            model_name=candidate,
                            messages=messages,
                            temperature=temperature,
                        )
                        used_model = candidate
                        _resolved_groq_model_cache[groq_cache_key] = candidate
                        logger.info(
                            "Resolved active Groq model '%s' (update GROQ_LLM_MODEL in env to skip 404).",
                            candidate,
                        )
                        break
                    except (APIStatusError, RateLimitError, APIConnectionError) as retry_exc:
                        last_exc = retry_exc
                        continue
        except (RateLimitError, APIConnectionError) as exc:
            logger.warning(
                "Groq LLM model '%s' failed (%s): %s",
                active_model,
                getattr(exc, "status_code", type(exc).__name__),
                str(exc)[:300],
            )
            last_exc = exc
        except Exception as exc:
            logger.exception("Unexpected error communicating with Groq LLM")
            raise AIServiceError(
                "Unexpected error communicating with Groq AI service.",
                status_code=502,
                error_code="GROQ_API_ERROR",
                details={"error_type": type(exc).__name__},
            ) from exc

        if response is None:
            status_val = getattr(last_exc, "status_code", None)
            reason_val = str(last_exc)[:300] if last_exc else "Unknown Groq error"
            raise AIServiceError(
                f"Groq AI request failed across models (status={status_val}): {reason_val}",
                status_code=502,
                error_code="GROQ_API_ERROR",
                details={
                    "models_tried": attempted_models,
                    "status_code": status_val,
                    "reason": reason_val,
                },
            ) from last_exc

        choices = getattr(response, "choices", None) or []
        raw_text = ""
        if choices:
            msg = getattr(choices[0], "message", None)
            raw_text = (getattr(msg, "content", "") or "").strip()

        if not raw_text:
            raise AIServiceError(
                "Groq AI service returned an empty response.",
                status_code=502,
                error_code="AI_EMPTY_RESPONSE",
            )

        cleaned_json = _extract_json_payload(raw_text)

        usage_obj = getattr(response, "usage", None)
        usage_meta = {
            "model_name": f"groq:{used_model}",
            "prompt_tokens": int(getattr(usage_obj, "prompt_tokens", 0) or 0)
            if usage_obj is not None
            else 0,
            "output_tokens": int(getattr(usage_obj, "completion_tokens", 0) or 0)
            if usage_obj is not None
            else 0,
            "total_tokens": int(getattr(usage_obj, "total_tokens", 0) or 0)
            if usage_obj is not None
            else 0,
            "has_usage_metadata": usage_obj is not None,
        }

        try:
            validated = self._validate_groq_json(cleaned_json, response_schema)
            if (
                "checklist_assessments" in response_schema.model_fields
                and len(getattr(validated, "checklist_assessments", []) or []) == 0
            ):
                raise ValueError(
                    "checklist_assessments must contain assessments for all 10 checklist activities."
                )
            return validated, usage_meta
        except (ValidationError, ValueError, json.JSONDecodeError) as exc:
            logger.warning(
                "Groq JSON output failed schema validation (%s); attempting 1 corrective retry...",
                str(exc)[:180],
            )
            correction_messages = [
                *messages,
                {"role": "assistant", "content": cleaned_json},
                {
                    "role": "user",
                    "content": (
                        f"Your previous JSON failed Pydantic validation with:\n{exc}\n\n"
                        f"Return ONLY the complete corrected JSON object with ALL required top-level keys "
                        f"{json.dumps(top_keys)}."
                    ),
                },
            ]
            try:
                retry_resp = groq_client.chat.completions.create(
                    model=used_model,
                    messages=correction_messages,
                    response_format={"type": "json_object"},
                    temperature=temperature,
                    max_tokens=4096,
                    timeout=30.0,
                )
                retry_choices = getattr(retry_resp, "choices", None) or []
                retry_raw = ""
                if retry_choices:
                    retry_msg = getattr(retry_choices[0], "message", None)
                    retry_raw = (getattr(retry_msg, "content", "") or "").strip()
                retry_clean = _extract_json_payload(retry_raw)
                retry_usage = getattr(retry_resp, "usage", None)
                if retry_usage is not None:
                    usage_meta["prompt_tokens"] += int(getattr(retry_usage, "prompt_tokens", 0) or 0)
                    usage_meta["output_tokens"] += int(getattr(retry_usage, "completion_tokens", 0) or 0)
                    usage_meta["total_tokens"] += int(getattr(retry_usage, "total_tokens", 0) or 0)
                    usage_meta["has_usage_metadata"] = True
                return self._validate_groq_json(retry_clean, response_schema), usage_meta
            except Exception as retry_exc:
                logger.warning("Groq JSON corrective retry failed: %s", retry_exc)
                raise AIServiceError(
                    "Groq AI response did not match the expected structured format.",
                    status_code=502,
                    error_code="AI_SCHEMA_VALIDATION_ERROR",
                ) from exc

    @staticmethod
    def _validate_groq_json(raw_json: str, response_schema: Type[SchemaT]) -> SchemaT:
        """Normalize common LLM JSON nesting/key/status quirks before strict Pydantic validation."""
        data = json.loads(raw_json)
        if isinstance(data, dict):
            ci = data.get("conversation_intelligence")

            # Lift misplaced or aliased checklist_assessments
            if "checklist_assessments" in response_schema.model_fields:
                existing_ca = data.get("checklist_assessments")
                if not existing_ca:
                    for key in (
                        "assessments",
                        "checklist",
                        "checklist_evaluation",
                        "checklist_items",
                        "checklist_results",
                    ):
                        if data.get(key):
                            data["checklist_assessments"] = data.pop(key)
                            break
                if not data.get("checklist_assessments") and isinstance(ci, dict):
                    for key in (
                        "checklist_assessments",
                        "assessments",
                        "checklist",
                        "checklist_items",
                    ):
                        if ci.get(key):
                            data["checklist_assessments"] = ci.pop(key)
                            break

                raw_ca = data.get("checklist_assessments")
                if isinstance(raw_ca, dict):
                    converted_ca = []
                    for k, v in raw_ca.items():
                        if isinstance(v, dict):
                            item_copy = dict(v)
                            item_copy.setdefault("activity_id", str(k))
                            converted_ca.append(item_copy)
                        elif isinstance(v, str):
                            converted_ca.append(
                                {
                                    "activity_id": str(k),
                                    "status": v,
                                    "rationale": "Evaluated from transcript.",
                                }
                            )
                    raw_ca = converted_ca
                    data["checklist_assessments"] = raw_ca

                if isinstance(raw_ca, list):
                    status_aliases = {
                        "COVERED": "COVERED_AND_ANSWERED",
                        "COVERED_AND_ANSWERED": "COVERED_AND_ANSWERED",
                        "DISCUSSED": "DISCUSSED_BUT_INCOMPLETE",
                        "INCOMPLETE": "DISCUSSED_BUT_INCOMPLETE",
                        "PARTIAL": "DISCUSSED_BUT_INCOMPLETE",
                        "DISCUSSED_BUT_INCOMPLETE": "DISCUSSED_BUT_INCOMPLETE",
                        "MISSED": "MISSED",
                        "NOT_APPLICABLE": "NOT_APPLICABLE_OR_INSUFFICIENT_EVIDENCE",
                        "NA": "NOT_APPLICABLE_OR_INSUFFICIENT_EVIDENCE",
                        "N/A": "NOT_APPLICABLE_OR_INSUFFICIENT_EVIDENCE",
                        "INSUFFICIENT_EVIDENCE": "NOT_APPLICABLE_OR_INSUFFICIENT_EVIDENCE",
                        "NOT_APPLICABLE_OR_INSUFFICIENT_EVIDENCE": "NOT_APPLICABLE_OR_INSUFFICIENT_EVIDENCE",
                    }
                    normalized_ca = []
                    for idx_item, item in enumerate(raw_ca):
                        if not isinstance(item, dict):
                            continue
                        obj = dict(item)
                        if not obj.get("activity_id"):
                            for alias in ("id", "activity", "name", "activity_name", "title"):
                                if obj.get(alias):
                                    obj["activity_id"] = str(obj[alias])
                                    break
                            else:
                                obj["activity_id"] = str(idx_item + 1)
                        raw_status = str(obj.get("status", "") or "").strip().upper().replace(" ", "_")
                        if raw_status in status_aliases:
                            if raw_status in ("NOT_APPLICABLE", "NA", "N/A") and not obj.get("internal_substatus"):
                                obj["internal_substatus"] = "NOT_APPLICABLE"
                            elif raw_status == "INSUFFICIENT_EVIDENCE" and not obj.get("internal_substatus"):
                                obj["internal_substatus"] = "INSUFFICIENT_EVIDENCE"
                            obj["status"] = status_aliases[raw_status]
                        if not obj.get("rationale"):
                            obj["rationale"] = "Evaluated from transcript evidence."
                        normalized_ca.append(obj)
                    data["checklist_assessments"] = normalized_ca

            # Normalize speaker_attributions aliases
            raw_sa = data.get("speaker_attributions")
            if isinstance(raw_sa, list):
                normalized_sa = []
                for sa in raw_sa:
                    if not isinstance(sa, dict):
                        continue
                    sa_obj = dict(sa)
                    if "segment_index" not in sa_obj and "index" in sa_obj:
                        sa_obj["segment_index"] = sa_obj.pop("index")
                    if "speaker" not in sa_obj and "role" in sa_obj:
                        sa_obj["speaker"] = sa_obj.pop("role")
                    normalized_sa.append(sa_obj)
                data["speaker_attributions"] = normalized_sa

            # Lift 'coaching' alias to 'draft_coaching' when present
            if (
                "draft_coaching" in response_schema.model_fields
                and "draft_coaching" not in data
                and isinstance(data.get("coaching"), dict)
            ):
                data["draft_coaching"] = data.pop("coaching")

            # Ensure required conversation_intelligence dict exists
            if "conversation_intelligence" in response_schema.model_fields and not isinstance(ci, dict):
                data["conversation_intelligence"] = {}
                ci = data["conversation_intelligence"]

            # Coerce null lists inside conversation_intelligence to []
            if isinstance(ci, dict):
                for k, v in list(ci.items()):
                    if v is None:
                        ci[k] = []

        return response_schema.model_validate(data)

    @staticmethod
    def _call_with_transient_retry(
        *,
        client: genai.Client,
        model: str,
        contents: List[Any] | str,
        config: dict[str, Any],
        max_retries: int = 1,
    ) -> Any:
        effective_config = _build_model_config(config, model)
        for attempt in range(max_retries + 1):
            try:
                return client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=effective_config,
                )
            except APIError as exc:
                code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
                if code == 400 and "thinking_config" in effective_config and "thinking" in str(exc).lower():
                    effective_config = dict(effective_config)
                    effective_config.pop("thinking_config", None)
                    return client.models.generate_content(
                        model=model,
                        contents=contents,
                        config=effective_config,
                    )
                if _is_transient_error(exc) and attempt < max_retries:
                    delay = 0.8 * (attempt + 1)
                    logger.warning(
                        "Transient Gemini error (%s) on model '%s'; retrying in %.1fs...",
                        code or "transient",
                        model,
                        delay,
                    )
                    time.sleep(delay)
                    continue
                raise

    def get_sdk_client(self) -> genai.Client:
        """Expose configured SDK client for transient operations."""
        return self._get_client()
