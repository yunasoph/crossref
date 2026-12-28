"""Typed application configuration backed by environment variables."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_DB_PLACEHOLDER_MARKERS = ("ep-example-123456", "user:password@")
_STORAGE_ENDPOINT_PLACEHOLDERS = ("url_s3", "your-branch")
_STORAGE_KEY_PLACEHOLDERS = {
    "",
    "key_id",
    "access_key",
    "nak_your_access_key_id",
    "your_secret_access_key",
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
    cors_origin_regex: str = r"^https://.*\.vercel\.app$"
    session_ttl_days: int = 30

    database_url: str = ""

    # Neon Object Storage / S3-compatible object storage (preferred)
    aws_endpoint_url_s3: str = ""
    aws_access_key_id: str = ""
    aws_secret_access_key: str = ""
    aws_region: str = "us-east-1"
    s3_bucket_name: str = "crossref-media"
    s3_public_base_url: str = ""
    s3_presign_expires_sec: int = 3600
    s3_sign_read_urls: bool = False

    # Legacy Cloudflare R2 aliases (kept optional for backward compatibility)
    r2_account_id: str = ""
    r2_access_key_id: str = ""
    r2_secret_access_key: str = ""
    r2_bucket_name: str = ""
    r2_public_base_url: str = ""
    r2_presign_expires_sec: int = 0

    # LLM, HuggingFace, and Modal tokens
    groq_api_key: str = ""
    hf_token: str = ""
    modal_token_id: str = ""
    modal_token_secret: str = ""

    # Upload guardrails (500 MB default video cap for Neon Free 5 GB limit)
    max_pdf_upload_bytes: int = 50 * 1024 * 1024
    max_pdf_pages: int = 250
    max_video_upload_bytes: int = 500 * 1024 * 1024
    max_github_repo_bytes: int = 100 * 1024 * 1024
    drift_git_log_depth: int = 150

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

    # Hybrid Search & Retrieval X-Ray (Phase 5)
    siglip_onnx_model_name: str = "Xenova/siglip-base-patch16-384"
    reranker_onnx_model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    query_cache_maxsize: int = 256
    rrf_k: int = 60
    rrf_weight_dense: float = 1.0
    rrf_weight_lexical: float = 0.9
    rrf_weight_siglip: float = 1.1
    rerank_top_n: int = 15

    # Two-Part Copilot, NLI & Rate Limits (Phase 6)
    nli_onnx_model_name: str = "Xenova/nli-deberta-v3-small"
    copilot_model_name: str = "qwen/qwen3.8-27b"
    groq_api_base_url: str = "https://api.groq.com/openai/v1"
    copilot_top_k: int = 6
    rate_limit_enabled: bool = True
    rate_limit_ingestions_per_day: int = 3
    rate_limit_copilot_per_day: int = 20

    @model_validator(mode="after")
    def _strip_string_fields(self) -> Settings:
        for field_name in type(self).model_fields:
            val = getattr(self, field_name)
            if isinstance(val, str):
                object.__setattr__(self, field_name, val.strip())
        return self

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
    def s3_endpoint_url(self) -> str:
        raw = self.aws_endpoint_url_s3.rstrip("/")
        if raw and not any(marker in raw for marker in _STORAGE_ENDPOINT_PLACEHOLDERS):
            return raw
        if self.r2_account_id and self.r2_account_id not in _STORAGE_KEY_PLACEHOLDERS:
            return f"https://{self.r2_account_id}.r2.cloudflarestorage.com"
        return ""

    @property
    def s3_resolved_access_key_id(self) -> str:
        return self.aws_access_key_id or self.r2_access_key_id

    @property
    def s3_resolved_secret_access_key(self) -> str:
        return self.aws_secret_access_key or self.r2_secret_access_key

    @property
    def s3_resolved_region(self) -> str:
        return self.aws_region or "auto"

    @property
    def s3_resolved_bucket_name(self) -> str:
        return self.s3_bucket_name or self.r2_bucket_name or "crossref-media"

    @property
    def s3_resolved_public_base_url(self) -> str:
        raw = self.s3_public_base_url or self.r2_public_base_url
        if raw and any(marker in raw for marker in _STORAGE_ENDPOINT_PLACEHOLDERS):
            return ""
        return raw.rstrip("/")

    @property
    def s3_resolved_presign_expires_sec(self) -> int:
        return self.s3_presign_expires_sec or self.r2_presign_expires_sec or 3600

    @property
    def storage_configured(self) -> bool:
        return (
            bool(self.s3_endpoint_url)
            and self.s3_resolved_access_key_id not in _STORAGE_KEY_PLACEHOLDERS
            and self.s3_resolved_secret_access_key not in _STORAGE_KEY_PLACEHOLDERS
            and bool(self.s3_resolved_bucket_name)
        )

    @property
    def r2_configured(self) -> bool:
        """Backward-compatible alias for storage_configured."""
        return self.storage_configured

    @property
    def llm_configured(self) -> bool:
        """Return True when a non-placeholder Groq API key is configured."""
        return self.groq_api_key.strip() not in {
            "",
            "gsk_your_groq_api_key",
            "your_groq_api_key",
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()


def reset_settings_cache() -> None:
    """Clear the cached settings instance (used in tests)."""
    get_settings.cache_clear()
