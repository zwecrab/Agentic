"""
API routes for document processing endpoints.
"""

import io
from typing import List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from app.core.config import get_settings
from app.core.logging import get_logger
from app.models.document import AIService, ExtractionResult, SystemHealth
from app.services.batch_service import get_batch_status, process_document_batch
from app.services.extraction_service import extract_document
from app.services.registry import get_service_registry

logger = get_logger(__name__)
settings = get_settings()

router = APIRouter()


@router.post("/extract", response_model=ExtractionResult)
async def extract_single_document(
    file: UploadFile = File(..., description="Document to process"),
    preferred_service: Optional[str] = Form(None, description="Preferred AI service (gemini, openai, anthropic)")
):
    """
    Extract table data from a single document and convert to CSV.
    
    Supports PNG, PDF, DOCX, and XLSX files up to the configured size limit.
    """
    
    try:
        # Validate file size
        file_content = await file.read()
        if len(file_content) > settings.max_file_size_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File size ({len(file_content)} bytes) exceeds maximum allowed size ({settings.max_file_size_bytes} bytes)"
            )
        
        # Reset file pointer for filename access
        await file.seek(0)
        
        # Validate preferred service
        preferred_ai_service = None
        if preferred_service:
            try:
                preferred_ai_service = AIService(preferred_service.lower())
            except ValueError:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid preferred service: {preferred_service}. Must be one of: gemini, openai, anthropic"
                )
        
        # Process document
        result = await extract_document(
            file_content,
            file.filename or "unknown",
            file.content_type,
            preferred_ai_service
        )
        
        logger.info(f"API extraction completed: {file.filename}")
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"API extraction failed: {file.filename if file else 'unknown'} - {e}")
        raise HTTPException(status_code=500, detail=f"Extraction failed: {str(e)}")


@router.post("/extract/batch")
async def extract_batch_documents(
    files: List[UploadFile] = File(..., description="Documents to process"),
    preferred_service: Optional[str] = Form(None, description="Preferred AI service (gemini, openai, anthropic)")
):
    """
    Extract table data from multiple documents in batch.
    
    Processes up to the configured batch size limit with rate limiting.
    """
    
    try:
        # Validate batch size
        if len(files) > settings.batch_size_limit:
            raise HTTPException(
                status_code=400,
                detail=f"Batch size ({len(files)}) exceeds maximum allowed ({settings.batch_size_limit})"
            )
        
        # Validate preferred service
        preferred_ai_service = None
        if preferred_service:
            try:
                preferred_ai_service = AIService(preferred_service.lower())
            except ValueError:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid preferred service: {preferred_service}"
                )
        
        # Prepare document data
        documents = []
        total_size = 0
        
        for file in files:
            file_content = await file.read()
            
            # Check individual file size
            if len(file_content) > settings.max_file_size_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"File {file.filename} exceeds maximum size limit"
                )
            
            total_size += len(file_content)
            
            # Check total batch size (reasonable limit)
            if total_size > settings.max_file_size_bytes * len(files):
                raise HTTPException(
                    status_code=413,
                    detail="Total batch size exceeds reasonable limits"
                )
            
            documents.append((file_content, file.filename or f"file_{len(documents)}", file.content_type))
        
        # Process batch
        result = await process_document_batch(documents, preferred_ai_service)
        
        logger.info(f"API batch extraction completed: {len(files)} files")
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"API batch extraction failed: {e}")
        raise HTTPException(status_code=500, detail=f"Batch extraction failed: {str(e)}")


@router.get("/batch/{batch_id}/status")
async def get_batch_processing_status(batch_id: str):
    """
    Get the status of a batch processing job.
    """
    
    try:
        status = await get_batch_status(batch_id)
        
        if status is None:
            raise HTTPException(
                status_code=404,
                detail=f"Batch {batch_id} not found or has expired"
            )
        
        return status
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get batch status: {batch_id} - {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get batch status: {str(e)}")


@router.get("/extract/{extraction_id}/csv")
async def download_csv(extraction_id: str):
    """
    Download CSV file for a completed extraction.
    
    Note: This is a placeholder endpoint. In a production system,
    you would store extraction results and retrieve them by ID.
    """
    
    # This is a placeholder - in production, you'd retrieve the result from storage
    raise HTTPException(
        status_code=501,
        detail="CSV download by extraction ID not implemented. Use the CSV content from the extraction response."
    )


@router.get("/health", response_model=SystemHealth)
async def get_system_health():
    """
    Get system health status including AI service availability.
    """
    
    try:
        registry = await get_service_registry()
        health = await registry.get_system_health()
        
        return health
        
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=500, detail=f"Health check failed: {str(e)}")


@router.get("/services/status")
async def get_services_status():
    """
    Get detailed status of all AI services.
    """
    
    try:
        registry = await get_service_registry()
        service_status = await registry.get_service_status()
        
        # Convert to serializable format
        status_dict = {}
        for service, status in service_status.items():
            status_dict[service.value] = {
                "available": status.available,
                "required": status.required,
                "status": status.status,
                "last_check": status.last_check.isoformat(),
                "error_message": status.error_message
            }
        
        return {
            "services": status_dict,
            "single_api_mode": registry.is_single_api_mode(),
            "available_services": [s.value for s in service_status.keys() if service_status[s].available]
        }
        
    except Exception as e:
        logger.error(f"Service status check failed: {e}")
        raise HTTPException(status_code=500, detail=f"Service status check failed: {str(e)}")


@router.post("/services/refresh")
async def refresh_services():
    """
    Refresh the status of all AI services.
    """
    
    try:
        registry = await get_service_registry()
        await registry.refresh_service_status()
        
        return {"message": "Service status refreshed successfully"}
        
    except Exception as e:
        logger.error(f"Service refresh failed: {e}")
        raise HTTPException(status_code=500, detail=f"Service refresh failed: {str(e)}")


@router.get("/info")
async def get_application_info():
    """
    Get application information and configuration.
    """
    
    try:
        from app import __version__
        
        return {
            "name": "Document-to-CSV Extraction Service",
            "version": __version__,
            "description": "Gemini-first document processing system for table extraction",
            "supported_formats": ["PNG", "PDF", "DOCX", "XLSX"],
            "configuration": {
                "max_file_size_mb": settings.max_file_size_mb,
                "batch_size_limit": settings.batch_size_limit,
                "processing_timeout_seconds": settings.processing_timeout_seconds,
                "single_api_mode": settings.is_single_api_mode,
                "available_services": settings.available_services,
                "confidence_thresholds": {
                    "minimum": settings.min_confidence_threshold,
                    "review_required": settings.review_confidence_threshold,
                    "high_quality": settings.high_quality_threshold
                }
            }
        }
        
    except Exception as e:
        logger.error(f"Failed to get application info: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get application info: {str(e)}")


# Additional utility endpoints

@router.get("/formats/supported")
async def get_supported_formats():
    """
    Get list of supported document formats.
    """
    
    from app.processors.factory import DocumentProcessorFactory
    
    supported_types = DocumentProcessorFactory.get_supported_types()
    
    return {
        "supported_formats": [doc_type.value for doc_type in supported_types],
        "format_details": {
            "png": {
                "description": "PNG image files",
                "processing_method": "OCR with Gemini Vision API",
                "typical_accuracy": "80-85% for clean images"
            },
            "pdf": {
                "description": "PDF documents (first page extracted as image)",
                "processing_method": "PDF to image conversion + OCR with Gemini Vision API",
                "typical_accuracy": "75-80% for clean documents"
            },
            "docx": {
                "description": "Microsoft Word documents",
                "processing_method": "Native text extraction + Gemini text processing",
                "typical_accuracy": "90-95% for native digital documents"
            },
            "xlsx": {
                "description": "Microsoft Excel spreadsheets",
                "processing_method": "Native data extraction + Gemini validation",
                "typical_accuracy": "95-98% for native spreadsheets"
            }
        }
    }


@router.post("/validate/document")
async def validate_document_format(
    file: UploadFile = File(..., description="Document to validate")
):
    """
    Validate if a document can be processed without actually processing it.
    """
    
    try:
        from app.processors.factory import DocumentProcessorFactory, create_processor_for_file
        
        # Check if format is supported
        if not DocumentProcessorFactory.is_supported_file(file.filename or "", file.content_type):
            return {
                "valid": False,
                "reason": "Unsupported file format",
                "supported_formats": [doc_type.value for doc_type in DocumentProcessorFactory.get_supported_types()]
            }
        
        # Check file size
        file_content = await file.read()
        if len(file_content) > settings.max_file_size_bytes:
            return {
                "valid": False,
                "reason": f"File size ({len(file_content)} bytes) exceeds maximum ({settings.max_file_size_bytes} bytes)"
            }
        
        # Validate document structure
        try:
            processor = create_processor_for_file(file.filename or "", file.content_type)
            is_valid = processor.validate_document(file_content, file.filename or "")
            
            if not is_valid:
                return {
                    "valid": False,
                    "reason": "Document appears to be corrupted or unreadable"
                }
            
            return {
                "valid": True,
                "document_type": processor.document_type.value,
                "file_size": len(file_content),
                "processing_hints": processor.get_processing_hints(file.filename or "")
            }
            
        except Exception as e:
            return {
                "valid": False,
                "reason": f"Document validation failed: {str(e)}"
            }
        
    except Exception as e:
        logger.error(f"Document validation failed: {e}")
        raise HTTPException(status_code=500, detail=f"Validation failed: {str(e)}")