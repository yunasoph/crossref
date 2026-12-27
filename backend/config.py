"""Typed application configuration backed by environment variables."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

_DB_PLACEHOLDER_MARKERS = ("ep-example-123456", "user:password@")
_R2_PLACEHOLDER_VALUES = {
    "",
    "your_cloudflare_account_id",
    "your_r2_access_key_id",
    "your_r2_secret_access_key",
}


class Settings(BaseSettings):
    """Runtime settings for CrossRef FastAPI gateway, pipeline workers, and CLI tools."""

    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = "development"
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"

    database_url: str = ""

    r2_account_id: str = ""
    r2_access_key_id: str = ""
    r2_secret_access_key: str = ""
    r2_bucket_name: str = "crossref-media"
    r2_public_base_url: str = ""
    r2_presign_expires_sec: int = 3600

    max_pdf_upload_bytes: int = 50 * 1024 * 1024
    max_video_upload_bytes: int = 2 * 1024 * 1024 * 1024

    pipeline_dispatch_mode: Literal["auto", "modal", "local", "disabled"] = "auto"
    max_video_duration_sec: int = 3600
    audio_chunk_sec: float = 300.0
    audio_overlap_sec: float = 5.0
    whisper_model_name: str = "Systran/faster-distil-whisper-large-v3"
    bge_model_name: str = "BAAI/bge-base-en-v1.5"
    ytdlp_proxy: str = ""
    ytdlp_cookies_b64: str = ""

    scene_change_threshold: float = 0.28
    min_keyframe_spacing_sec: float = 4.0
    max_keyframes_per_hour: int = 60
    max_keyframes_per_video: int = 60
    phash_dedup_max_distance: int = 5
    webp_max_width: int = 1280
    webp_quality: int = 80
    vision_batch_size: int = 8
    vlm_model_name: str = "Qwen/Qwen2.5-VL-7B-Instruct"
    siglip_model_name: str = "google/siglip-base-patch16-384"

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def db_configured(self) -> bool:
        url = self.database_url.strip()
        if not url:
            return False
        return not any(marker in url for marker in _DB_PLACEHOLDER_MARKERS)

    @property
    def r2_configured(self) -> bool:
        return (
            self.r2_account_id.strip() not in _R2_PLACEHOLDER_VALUES
            and self.r2_access_key_id.strip() not in _R2_PLACEHOLDER_VALUES
            and self.r2_secret_access_key.strip() not in _R2_PLACEHOLDER_VALUES
            and bool(self.r2_bucket_name.strip())
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()


def reset_settings_cache() -> None:
    """Clear the cached settings instance (used in tests)."""
    get_settings.cache_clear()
