"""
Configuration management for the document-to-CSV extraction application.

This module provides a flexible configuration system that gracefully handles
missing optional API keys while ensuring Gemini API is always available.
"""

import os
from pathlib import Path
from typing import List, Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings with Gemini-first architecture support."""

    # ===== REQUIRED GEMINI CONFIGURATION =====
    gemini_api_key: str = Field(
        ...,
        description="Google Gemini API key (REQUIRED - system won't work without this)",
    )

    # ===== OPTIONAL AI API CONFIGURATION =====
    openai_api_key: Optional[str] = Field(
        default=None,
        description="OpenAI API key (Optional - for enhanced functionality)",
    )
    openai_base_url: str = Field(
        default="https://api.openai.com/v1",
        description="OpenAI API base URL (can be Azure endpoint)",
    )

    anthropic_api_key: Optional[str] = Field(
        default=None,
        description="Anthropic Claude API key (Optional - for enhanced functionality)",
    )

    # ===== SERVER CONFIGURATION =====
    host: str = Field(default="0.0.0.0", description="Server host")
    port: int = Field(default=8000, ge=1, le=65535, description="Server port")
    debug: bool = Field(default=False, description="Debug mode")
    log_level: str = Field(default="INFO", description="Logging level")

    # ===== PROCESSING CONFIGURATION =====
    max_file_size_mb: int = Field(
        default=10, ge=1, le=100, description="Maximum file size in MB"
    )
    batch_size_limit: int = Field(
        default=50, ge=1, le=1000, description="Maximum batch size"
    )
    processing_timeout_seconds: int = Field(
        default=60, ge=10, le=300, description="Processing timeout in seconds"
    )

    # ===== RATE LIMITING (GEMINI DEFAULTS) =====
    gemini_requests_per_minute: int = Field(
        default=60, ge=1, le=300, description="Gemini API requests per minute"
    )
    gemini_concurrent_requests: int = Field(
        default=5, ge=1, le=20, description="Gemini concurrent requests"
    )

    # ===== QUALITY THRESHOLDS =====
    min_confidence_threshold: int = Field(
        default=40,
        ge=0,
        le=100,
        description="Minimum confidence for valid extraction",
    )
    review_confidence_threshold: int = Field(
        default=70,
        ge=0,
        le=100,
        description="Confidence threshold for human review",
    )
    high_quality_threshold: int = Field(
        default=80,
        ge=0,
        le=100,
        description="High quality confidence threshold",
    )

    # ===== STORAGE CONFIGURATION =====
    temp_files_cleanup_hours: int = Field(
        default=1, ge=1, le=24, description="Temporary files cleanup interval (hours)"
    )
    results_retention_days: int = Field(
        default=7, ge=1, le=365, description="Results retention period (days)"
    )

    # ===== RETRY CONFIGURATION =====
    max_retries: int = Field(
        default=3, ge=1, le=10, description="Maximum retry attempts"
    )
    retry_delay_seconds: int = Field(
        default=2, ge=1, le=30, description="Retry delay in seconds"
    )

    # ===== MONITORING =====
    enable_metrics: bool = Field(
        default=True, description="Enable Prometheus metrics"
    )
    metrics_port: int = Field(
        default=9090, ge=1024, le=65535, description="Metrics server port"
    )

    # ===== DEVELOPMENT =====
    enable_docs: bool = Field(default=True, description="Enable API documentation")
    cors_origins: List[str] = Field(
        default=["http://localhost:3000", "http://localhost:8080"],
        description="CORS allowed origins",
    )

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        """Validate log level."""
        valid_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if v.upper() not in valid_levels:
            raise ValueError(f"Log level must be one of {valid_levels}")
        return v.upper()

    @field_validator("min_confidence_threshold", "review_confidence_threshold", "high_quality_threshold")
    @classmethod
    def validate_thresholds_order(cls, v: int, info) -> int:
        """Ensure confidence thresholds are in logical order."""
        if info.field_name == "review_confidence_threshold":
            # This will be validated later when all fields are available
            pass
        elif info.field_name == "high_quality_threshold":
            # This will be validated later when all fields are available
            pass
        return v

    def model_post_init(self, __context) -> None:
        """Post-initialization validation."""
        # Validate threshold ordering
        if not (
            self.min_confidence_threshold
            <= self.review_confidence_threshold
            <= self.high_quality_threshold
        ):
            raise ValueError(
                "Confidence thresholds must be ordered: "
                "min_confidence <= review_confidence <= high_quality"
            )

    @property
    def has_openai(self) -> bool:
        """Check if OpenAI API is available."""
        return self.openai_api_key is not None and len(self.openai_api_key.strip()) > 0

    @property
    def has_anthropic(self) -> bool:
        """Check if Anthropic API is available."""
        return (
            self.anthropic_api_key is not None
            and len(self.anthropic_api_key.strip()) > 0
        )

    @property
    def available_services(self) -> List[str]:
        """Get list of available AI services."""
        services = ["gemini"]  # Gemini is always available (required)
        if self.has_openai:
            services.append("openai")
        if self.has_anthropic:
            services.append("anthropic")
        return services

    @property
    def is_single_api_mode(self) -> bool:
        """Check if running in single-API (Gemini only) mode."""
        return len(self.available_services) == 1

    @property
    def max_file_size_bytes(self) -> int:
        """Get maximum file size in bytes."""
        return self.max_file_size_mb * 1024 * 1024

    class Config:
        """Pydantic configuration."""

        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False
        extra = "ignore"


# Global settings instance
settings = Settings()


def get_settings() -> Settings:
    """Get application settings instance."""
    return settings


def validate_required_services() -> None:
    """Validate that required services are available."""
    if not settings.gemini_api_key:
        raise ValueError(
            "GEMINI_API_KEY is required. The system cannot function without it. "
            "Please set your Gemini API key in the .env file or environment variables."
        )


def get_service_status() -> dict:
    """Get status of all configured AI services."""
    return {
        "gemini": {
            "available": True,
            "required": True,
            "status": "configured" if settings.gemini_api_key else "missing",
        },
        "openai": {
            "available": settings.has_openai,
            "required": False,
            "status": "configured" if settings.has_openai else "optional",
        },
        "anthropic": {
            "available": settings.has_anthropic,
            "required": False,
            "status": "configured" if settings.has_anthropic else "optional",
        },
    }


def print_service_status() -> None:
    """Print service configuration status to console."""
    status = get_service_status()
    
    print("=== AI Service Configuration Status ===")
    for service, info in status.items():
        status_symbol = "[OK]" if info["available"] else ("[ERROR]" if info["required"] else "[SKIP]")
        requirement = "REQUIRED" if info["required"] else "OPTIONAL"
        print(f"{status_symbol} {service.upper()}: {info['status'].upper()} ({requirement})")
    
    if settings.is_single_api_mode:
        print("\n[INFO] Running in SINGLE-API MODE (Gemini only)")
        print("   - Full functionality available with Gemini")
        print("   - Add OpenAI/Claude keys for enhanced features")
    else:
        print(f"\n[INFO] Running in MULTI-API MODE ({len(settings.available_services)} services)")
        print("   - Enhanced accuracy and reliability available")
    
    print("=" * 42)