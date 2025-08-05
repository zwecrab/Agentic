"""
Logging configuration for the document-to-CSV extraction application.
"""

import sys
from pathlib import Path
from typing import Any, Dict

from loguru import logger

from app.core.config import get_settings


def setup_logging() -> None:
    """Configure application logging with Loguru."""
    settings = get_settings()
    
    # Remove default handler
    logger.remove()
    
    # Console handler with color and formatting
    logger.add(
        sys.stdout,
        level=settings.log_level,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
            "<level>{message}</level>"
        ),
        colorize=True,
        backtrace=True,
        diagnose=True,
    )
    
    # File handler for persistent logging
    log_path = Path("logs")
    log_path.mkdir(exist_ok=True)
    
    logger.add(
        log_path / "app.log",
        level="INFO",
        format=(
            "{time:YYYY-MM-DD HH:mm:ss} | "
            "{level: <8} | "
            "{name}:{function}:{line} | "
            "{message}"
        ),
        rotation="1 day",
        retention="7 days",
        compression="zip",
        backtrace=True,
        diagnose=True,
    )
    
    # Error file handler
    logger.add(
        log_path / "errors.log",
        level="ERROR",
        format=(
            "{time:YYYY-MM-DD HH:mm:ss} | "
            "{level: <8} | "
            "{name}:{function}:{line} | "
            "{message} | "
            "{extra}"
        ),
        rotation="1 week",
        retention="4 weeks",
        compression="zip",
        backtrace=True,
        diagnose=True,
    )
    
    logger.info("Logging configured successfully")


def get_logger(name: str) -> Any:
    """Get a logger instance for a specific module."""
    return logger.bind(name=name)


def log_service_status(service_status: Dict[str, Any]) -> None:
    """Log AI service configuration status."""
    logger.info("AI Service Configuration Status:")
    for service, info in service_status.items():
        if info["available"]:
            logger.info(f"✓ {service.upper()}: {info['status'].upper()}")
        elif info["required"]:
            logger.error(f"✗ {service.upper()}: {info['status'].upper()} (REQUIRED)")
        else:
            logger.info(f"○ {service.upper()}: {info['status'].upper()} (OPTIONAL)")


def log_processing_start(file_name: str, file_size: int, service: str) -> None:
    """Log the start of document processing."""
    logger.info(
        f"Starting document processing",
        extra={
            "file_name": file_name,
            "file_size_mb": round(file_size / (1024 * 1024), 2),
            "ai_service": service,
        }
    )


def log_processing_complete(
    file_name: str, 
    processing_time: float, 
    confidence_score: float,
    rows_extracted: int
) -> None:
    """Log successful document processing completion."""
    logger.info(
        f"Document processing completed successfully",
        extra={
            "file_name": file_name,
            "processing_time_seconds": round(processing_time, 2),
            "confidence_score": confidence_score,
            "rows_extracted": rows_extracted,
        }
    )


def log_processing_error(
    file_name: str, 
    error: str, 
    processing_time: float = 0.0
) -> None:
    """Log document processing errors."""
    logger.error(
        f"Document processing failed",
        extra={
            "file_name": file_name,
            "error": error,
            "processing_time_seconds": round(processing_time, 2),
        }
    )


def log_api_call(service: str, operation: str, duration: float, success: bool) -> None:
    """Log AI service API calls."""
    log_level = "info" if success else "warning"
    getattr(logger, log_level)(
        f"API call completed",
        extra={
            "service": service,
            "operation": operation,
            "duration_seconds": round(duration, 3),
            "success": success,
        }
    )