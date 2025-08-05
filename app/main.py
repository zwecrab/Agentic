"""
Main FastAPI application entry point.

This module sets up the FastAPI application with all routes, middleware,
and configuration for the document-to-CSV extraction service.
"""

import os
from contextlib import asynccontextmanager
from typing import Dict

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import router
from app.core.config import get_settings, print_service_status, validate_required_services
from app.core.logging import get_logger, setup_logging
from app.services.registry import validate_system_requirements

# Setup logging first
setup_logging()
logger = get_logger(__name__)
settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    
    # Startup
    logger.info("Starting Document-to-CSV Extraction Service...")
    
    try:
        # Validate configuration
        validate_required_services()
        
        # Initialize and validate AI services
        await validate_system_requirements()
        
        # Print service status
        print_service_status()
        
        logger.info("✓ Application startup completed successfully")
        
    except Exception as e:
        logger.error(f"✗ Application startup failed: {e}")
        raise
    
    yield
    
    # Shutdown
    logger.info("Shutting down Document-to-CSV Extraction Service...")


# Create FastAPI application
app = FastAPI(
    title="Document-to-CSV Extraction Service",
    description=(
        "A Gemini-first document processing system that extracts tabular data from "
        "PNG, PDF, DOCX, and XLSX files and converts them to standardized CSV format. "
        "\n\n"
        "**Key Features:**\n"
        "- Supports PNG, PDF, DOCX, XLSX document formats\n"
        "- Gemini AI as primary processing engine with optional OpenAI/Claude integration\n"
        "- Batch processing with rate limiting\n"
        "- Quality assessment and confidence scoring\n"
        "- RESTful API with comprehensive error handling\n"
        "\n\n"
        "**Requirements:**\n"
        "- Google Gemini API key (required)\n"
        "- OpenAI API key (optional for enhanced features)\n"
        "- Claude/Anthropic API key (optional for enhanced features)\n"
    ),
    version="1.0.0",
    docs_url="/docs" if settings.enable_docs else None,
    redoc_url="/redoc" if settings.enable_docs else None,
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Global exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Global exception handler for unhandled errors."""
    
    logger.error(f"Unhandled exception: {request.method} {request.url} - {exc}")
    
    return JSONResponse(
        status_code=500,
        content={
            "detail": "Internal server error",
            "type": "internal_error",
            "request_id": getattr(request.state, "request_id", None)
        }
    )


# Custom HTTP exception handler
@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """Custom HTTP exception handler."""
    
    logger.warning(f"HTTP exception: {request.method} {request.url} - {exc.status_code}: {exc.detail}")
    
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "detail": exc.detail,
            "type": "http_error",
            "status_code": exc.status_code,
            "request_id": getattr(request.state, "request_id", None)
        }
    )


# Include API routes
app.include_router(router, prefix="/api/v1", tags=["Document Processing"])


# Root endpoint
@app.get("/", tags=["System"])
async def root():
    """Root endpoint with service information."""
    
    return {
        "name": "Document-to-CSV Extraction Service",
        "version": "1.0.0",
        "status": "operational",
        "description": "Gemini-first document processing for table extraction",
        "api_docs": "/docs" if settings.enable_docs else "disabled",
        "supported_formats": ["PNG", "PDF", "DOCX", "XLSX"],
        "endpoints": {
            "extract_single": "/api/v1/extract",
            "extract_batch": "/api/v1/extract/batch",
            "health_check": "/api/v1/health",
            "service_status": "/api/v1/services/status",
            "supported_formats": "/api/v1/formats/supported"
        }
    }


# Health check endpoint (also available at root level)
@app.get("/health", tags=["System"])
async def health_simple():
    """Simple health check endpoint."""
    
    try:
        from app.services.registry import get_service_registry
        
        registry = await get_service_registry()
        health = await registry.get_system_health()
        
        return {
            "status": "healthy" if health.is_healthy else "unhealthy",
            "gemini_available": any(
                service.service.value == "gemini" and service.available 
                for service in health.services
            ),
            "single_api_mode": health.single_api_mode,
            "available_services": health.available_services
        }
        
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return {
            "status": "unhealthy",
            "error": str(e)
        }


# Request middleware for logging and request tracking
@app.middleware("http")
async def logging_middleware(request: Request, call_next):
    """Request logging and tracking middleware."""
    
    import time
    import uuid
    
    # Generate request ID
    request_id = str(uuid.uuid4())[:8]
    request.state.request_id = request_id
    
    # Log request start
    start_time = time.time()
    logger.info(f"Request started: {request.method} {request.url} (ID: {request_id})")
    
    # Process request
    response = await call_next(request)
    
    # Log request completion
    duration = time.time() - start_time
    logger.info(
        f"Request completed: {request.method} {request.url} "
        f"(ID: {request_id}, Status: {response.status_code}, Duration: {duration:.3f}s)"
    )
    
    # Add request ID to response headers
    response.headers["X-Request-ID"] = request_id
    
    return response


if __name__ == "__main__":
    import uvicorn
    
    # Run the application
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        log_level=settings.log_level.lower(),
        access_log=True
    )