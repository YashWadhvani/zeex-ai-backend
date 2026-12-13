"""Application settings and environment configuration."""

from functools import lru_cache
from pathlib import Path
from typing import List, Literal, Optional

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Load .env file if present without overriding existing environment variables
load_dotenv(override=False)

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Typed application settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = Field(default="Zeex AI - AI-Powered Sales Coach API")
    app_version: str = Field(default="1.0.0")
    app_host: str = Field(default="0.0.0.0")
    app_port: int = Field(default=8000, ge=1, le=65535)
    debug: bool = Field(default=False)

    gemini_api_key: str = Field(default="")
    gemini_model: str = Field(default="gemini-2.5-flash")
    gemini_input_cost_per_1m_tokens: Optional[float] = Field(default=None, ge=0.0)
    gemini_output_cost_per_1m_tokens: Optional[float] = Field(default=None, ge=0.0)

    stt_provider: Literal["whisper", "gemini"] = Field(default="whisper")
    stt_fallback_to_gemini: bool = Field(default=False)
    whisper_model_size: str = Field(default="base")
    whisper_device: str = Field(default="cpu")
    whisper_compute_type: str = Field(default="int8")
    whisper_vad_filter: bool = Field(default=True)
    whisper_cpu_threads: int = Field(default=2, ge=1, le=32)

    database_url: str = Field(default="sqlite:///./zeex_ai.db")

    max_audio_size_mb: int = Field(default=50, ge=1, le=500)
    inline_audio_limit_mb: int = Field(default=18, ge=1, le=20)

    cors_origins: str = Field(default="*")
    seed_demo_supervisor_data: bool = Field(default=True)

    checklist_path: Path = Field(default=BASE_DIR / "data" / "checklist.json")

    @property
    def max_audio_size_bytes(self) -> int:
        return self.max_audio_size_mb * 1024 * 1024

    @property
    def inline_audio_limit_bytes(self) -> int:
        return self.inline_audio_limit_mb * 1024 * 1024

    @property
    def cors_origins_list(self) -> List[str]:
        raw = self.cors_origins.strip()
        if not raw:
            return ["*"]
        if raw == "*":
            return ["*"]
        return [origin.strip() for origin in raw.split(",") if origin.strip()]

    @property
    def is_gemini_configured(self) -> bool:
        key = (self.gemini_api_key or "").strip()
        if not key:
            return False
        placeholders = {
            "your_gemini_api_key_here",
            "changeme",
            "placeholder",
            "none",
        }
        return key.lower() not in placeholders


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
