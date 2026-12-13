"""Shared Google GenAI SDK client and structured output helper with 404 model discovery."""

import hashlib
import logging
import re
import time
from typing import Any, Dict, List, Optional, Tuple, Type, TypeVar

from google import genai
from google.genai.errors import APIError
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
                candidates = [
                    m for m in self._discover_active_models(client) if m != active_model
                ]
                last_exc: Exception = exc
                for candidate in candidates[:3]:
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
                        last_exc = retry_exc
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
                        details={"model": active_model, "status_code": status_val},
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
