"""
Data models for document processing and extraction results.
"""

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, Field, field_validator


class DocumentType(str, Enum):
    """Supported document types."""
    PNG = "png"
    PDF = "pdf"
    DOCX = "docx"
    XLSX = "xlsx"


class ProcessingStatus(str, Enum):
    """Document processing status."""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class QualityLevel(str, Enum):
    """Quality assessment levels."""
    HIGH = "high"      # >80% confidence
    MEDIUM = "medium"  # 60-80% confidence
    LOW = "low"        # 40-60% confidence
    FAILED = "failed"  # <40% confidence


class AIService(str, Enum):
    """Available AI services."""
    GEMINI = "gemini"
    OPENAI = "openai"
    ANTHROPIC = "anthropic"


class DocumentInfo(BaseModel):
    """Document information and metadata."""
    
    filename: str = Field(..., description="Original filename")
    file_size: int = Field(..., ge=0, description="File size in bytes")
    document_type: DocumentType = Field(..., description="Document type")
    content_type: str = Field(..., description="MIME content type")
    upload_timestamp: datetime = Field(default_factory=datetime.utcnow)
    
    @field_validator("filename")
    @classmethod
    def validate_filename(cls, v: str) -> str:
        """Validate filename is not empty."""
        if not v or not v.strip():
            raise ValueError("Filename cannot be empty")
        return v.strip()


class TableStructure(BaseModel):
    """Information about extracted table structure."""
    
    rows: int = Field(..., ge=0, description="Number of rows")
    columns: int = Field(..., ge=0, description="Number of columns")
    has_header: bool = Field(default=True, description="Whether table has header row")
    merged_cells: int = Field(default=0, ge=0, description="Number of merged cells detected")
    multi_page: bool = Field(default=False, description="Whether table spans multiple pages")
    

class ConfidenceMetrics(BaseModel):
    """Confidence and quality metrics for extraction."""
    
    overall_confidence: float = Field(..., ge=0, le=100, description="Overall extraction confidence")
    structure_confidence: float = Field(..., ge=0, le=100, description="Table structure confidence")
    content_confidence: float = Field(..., ge=0, le=100, description="Content extraction confidence")
    ocr_quality: Optional[float] = Field(None, ge=0, le=100, description="OCR quality for image-based docs")
    
    @property
    def quality_level(self) -> QualityLevel:
        """Determine quality level based on overall confidence."""
        if self.overall_confidence >= 80:
            return QualityLevel.HIGH
        elif self.overall_confidence >= 60:
            return QualityLevel.MEDIUM
        elif self.overall_confidence >= 40:
            return QualityLevel.LOW
        else:
            return QualityLevel.FAILED


class ProcessingMetrics(BaseModel):
    """Processing performance metrics."""
    
    processing_time_seconds: float = Field(..., ge=0, description="Total processing time")
    api_calls_made: int = Field(default=1, ge=1, description="Number of API calls made")
    retries_attempted: int = Field(default=0, ge=0, description="Number of retries attempted")
    service_used: AIService = Field(..., description="Primary AI service used")
    preprocessing_time: Optional[float] = Field(None, ge=0, description="Preprocessing time")
    ai_processing_time: Optional[float] = Field(None, ge=0, description="AI service processing time")
    postprocessing_time: Optional[float] = Field(None, ge=0, description="Postprocessing time")


class ExtractionResult(BaseModel):
    """Complete extraction result for a document."""
    
    # Document information
    document_info: DocumentInfo = Field(..., description="Document metadata")
    
    # Processing information
    processing_status: ProcessingStatus = Field(..., description="Processing status")
    processing_timestamp: datetime = Field(default_factory=datetime.utcnow)
    
    # Extraction results
    table_data: Optional[List[List[str]]] = Field(None, description="Extracted table data as 2D array")
    csv_content: Optional[str] = Field(None, description="Generated CSV content")
    
    # Structure and quality information
    table_structure: Optional[TableStructure] = Field(None, description="Table structure information")
    confidence_metrics: Optional[ConfidenceMetrics] = Field(None, description="Confidence metrics")
    processing_metrics: Optional[ProcessingMetrics] = Field(None, description="Processing metrics")
    
    # Error information
    error_message: Optional[str] = Field(None, description="Error message if processing failed")
    warnings: List[str] = Field(default_factory=list, description="Processing warnings")
    
    @property
    def is_successful(self) -> bool:
        """Check if extraction was successful."""
        return (
            self.processing_status == ProcessingStatus.COMPLETED
            and self.table_data is not None
            and len(self.table_data) > 0
        )
    
    @property
    def needs_review(self) -> bool:
        """Check if extraction needs human review."""
        if not self.confidence_metrics:
            return True
        return self.confidence_metrics.quality_level in [QualityLevel.LOW, QualityLevel.FAILED]
    
    @property
    def row_count(self) -> int:
        """Get number of rows extracted."""
        return len(self.table_data) if self.table_data else 0
    
    @property
    def column_count(self) -> int:
        """Get number of columns extracted."""
        return len(self.table_data[0]) if self.table_data and len(self.table_data) > 0 else 0


class BatchProcessingRequest(BaseModel):
    """Request model for batch processing."""
    
    document_ids: List[str] = Field(..., min_items=1, max_items=50, description="Document IDs to process")
    service_preference: Optional[AIService] = Field(None, description="Preferred AI service")
    quality_threshold: Optional[float] = Field(None, ge=0, le=100, description="Minimum quality threshold")
    
    @field_validator("document_ids")
    @classmethod
    def validate_document_ids(cls, v: List[str]) -> List[str]:
        """Validate document IDs are not empty."""
        if not all(doc_id.strip() for doc_id in v):
            raise ValueError("All document IDs must be non-empty")
        return v


class BatchProcessingResult(BaseModel):
    """Result model for batch processing."""
    
    batch_id: str = Field(..., description="Unique batch identifier")
    total_documents: int = Field(..., ge=0, description="Total documents in batch")
    successful_extractions: int = Field(..., ge=0, description="Number of successful extractions")
    failed_extractions: int = Field(..., ge=0, description="Number of failed extractions")
    processing_time_seconds: float = Field(..., ge=0, description="Total batch processing time")
    
    results: List[ExtractionResult] = Field(..., description="Individual extraction results")
    
    # Summary statistics
    average_confidence: Optional[float] = Field(None, ge=0, le=100, description="Average confidence score")
    high_quality_count: int = Field(default=0, ge=0, description="Number of high-quality extractions")
    needs_review_count: int = Field(default=0, ge=0, description="Number needing human review")
    
    @property
    def success_rate(self) -> float:
        """Calculate batch success rate as percentage."""
        if self.total_documents == 0:
            return 0.0
        return (self.successful_extractions / self.total_documents) * 100
    
    @property
    def quality_distribution(self) -> Dict[str, int]:
        """Get distribution of quality levels."""
        distribution = {level.value: 0 for level in QualityLevel}
        
        for result in self.results:
            if result.confidence_metrics:
                level = result.confidence_metrics.quality_level.value
                distribution[level] += 1
        
        return distribution


class ServiceStatus(BaseModel):
    """AI service status information."""
    
    service: AIService = Field(..., description="Service name")
    available: bool = Field(..., description="Whether service is available")
    required: bool = Field(..., description="Whether service is required")
    status: str = Field(..., description="Service status description")
    last_check: datetime = Field(default_factory=datetime.utcnow)
    error_message: Optional[str] = Field(None, description="Error message if unavailable")


class SystemHealth(BaseModel):
    """Overall system health status."""
    
    services: List[ServiceStatus] = Field(..., description="Status of all AI services")
    single_api_mode: bool = Field(..., description="Whether running in single-API mode")
    available_services: List[str] = Field(..., description="List of available service names")
    
    # Performance metrics
    total_documents_processed: int = Field(default=0, ge=0, description="Total documents processed")
    successful_extractions: int = Field(default=0, ge=0, description="Total successful extractions")
    average_processing_time: Optional[float] = Field(None, ge=0, description="Average processing time")
    
    @property
    def overall_success_rate(self) -> float:
        """Calculate overall success rate."""
        if self.total_documents_processed == 0:
            return 0.0
        return (self.successful_extractions / self.total_documents_processed) * 100
    
    @property
    def is_healthy(self) -> bool:
        """Check if system is healthy (at least Gemini is available)."""
        return any(
            service.service == AIService.GEMINI and service.available 
            for service in self.services
        )