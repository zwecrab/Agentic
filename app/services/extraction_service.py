"""
Main extraction service that orchestrates document processing and table extraction.

This service integrates document processors, AI services, and CSV conversion
to provide a complete document-to-CSV extraction pipeline.
"""

import time
from typing import List, Optional, Tuple, Union

from app.core.config import get_settings
from app.core.logging import get_logger, log_processing_complete, log_processing_error, log_processing_start
from app.models.document import (
    AIService,
    ConfidenceMetrics,
    DocumentInfo,
    DocumentType,
    ExtractionResult,
    ProcessingMetrics,
    ProcessingStatus,
    TableStructure,
)
from app.processors.factory import DocumentProcessorFactory, create_processor_for_file
from app.services.registry import get_best_service, get_primary_service
from app.utils.csv_utils import get_csv_info, table_to_csv, validate_csv

logger = get_logger(__name__)
settings = get_settings()


class ExtractionService:
    """Main service for document-to-CSV extraction."""
    
    def __init__(self):
        self.processor_factory = DocumentProcessorFactory()
    
    async def extract_tables_from_document(
        self,
        file_data: bytes,
        filename: str,
        content_type: Optional[str] = None,
        preferred_service: Optional[AIService] = None
    ) -> ExtractionResult:
        """
        Extract tables from document and convert to CSV.
        
        Args:
            file_data: Raw file bytes
            filename: Original filename
            content_type: MIME content type
            preferred_service: Preferred AI service to use
            
        Returns:
            Complete extraction result
        """
        
        start_time = time.time()
        
        # Create document info
        document_info = DocumentInfo(
            filename=filename,
            file_size=len(file_data),
            document_type=self._detect_document_type(filename, content_type),
            content_type=content_type or "application/octet-stream"
        )
        
        # Initialize result with basic info
        result = ExtractionResult(
            document_info=document_info,
            processing_status=ProcessingStatus.PROCESSING
        )
        
        try:
            log_processing_start(filename, len(file_data), "auto")
            
            # Step 1: Document Processing
            processor, content = await self._process_document(file_data, filename, content_type)
            
            # Step 2: AI Extraction
            ai_service = await get_best_service(
                document_type=document_info.document_type.value,
                prefer_service=preferred_service
            )
            
            table_data, confidence_metrics = await self._extract_with_ai(
                ai_service, content, filename, processor
            )
            
            # Step 3: CSV Conversion
            csv_content = await self._convert_to_csv(table_data, filename, confidence_metrics)
            
            # Step 4: Quality Assessment
            table_structure = self._analyze_table_structure(table_data, confidence_metrics)
            
            # Step 5: Create Processing Metrics
            processing_time = time.time() - start_time
            processing_metrics = ProcessingMetrics(
                processing_time_seconds=processing_time,
                service_used=ai_service.service_type,
                api_calls_made=1,  # Basic implementation
                retries_attempted=0  # TODO: Track actual retries
            )
            
            # Update result with success
            result.processing_status = ProcessingStatus.COMPLETED
            result.table_data = table_data
            result.csv_content = csv_content
            result.table_structure = table_structure
            result.confidence_metrics = confidence_metrics
            result.processing_metrics = processing_metrics
            
            log_processing_complete(
                filename, 
                processing_time, 
                confidence_metrics.overall_confidence,
                len(table_data)
            )
            
            logger.info(f"✓ Extraction completed successfully: {filename}")
            
        except Exception as e:
            processing_time = time.time() - start_time
            error_message = str(e)
            
            log_processing_error(filename, error_message, processing_time)
            
            # Update result with error
            result.processing_status = ProcessingStatus.FAILED
            result.error_message = error_message
            result.processing_metrics = ProcessingMetrics(
                processing_time_seconds=processing_time,
                service_used=AIService.GEMINI,  # Default
                api_calls_made=0,
                retries_attempted=0
            )
            
            logger.error(f"✗ Extraction failed: {filename} - {error_message}")
        
        return result
    
    async def _process_document(
        self, 
        file_data: bytes, 
        filename: str, 
        content_type: Optional[str]
    ) -> Tuple[object, Union[bytes, str]]:
        """Process document and extract content."""
        
        try:
            # Create appropriate processor
            processor = create_processor_for_file(filename, content_type)
            
            # Validate document
            if not processor.validate_document(file_data, filename):
                raise ValueError(f"Document validation failed: {filename}")
            
            # Extract content
            content = await processor.extract_content(file_data, filename)
            
            # Preprocess for AI
            processed_content = await processor.preprocess_for_ai(content, filename)
            
            logger.info(f"Document processing complete: {filename}")
            
            return processor, processed_content
            
        except Exception as e:
            logger.error(f"Document processing failed: {filename} - {e}")
            raise
    
    async def _extract_with_ai(
        self,
        ai_service,
        content: Union[bytes, str],
        filename: str,
        processor
    ) -> Tuple[List[List[str]], ConfidenceMetrics]:
        """Extract table data using AI service."""
        
        try:
            # Choose extraction method based on content type
            if isinstance(content, bytes):
                # Image-based extraction
                table_data, confidence_metrics = await ai_service.extract_table_from_image(
                    content, filename
                )
            else:
                # Text-based extraction
                table_data, confidence_metrics = await ai_service.extract_table_from_text(
                    content, filename
                )
            
            # Validate extraction quality
            if confidence_metrics.overall_confidence < settings.min_confidence_threshold:
                logger.warning(
                    f"Low confidence extraction: {filename} "
                    f"({confidence_metrics.overall_confidence:.1f}%)"
                )
            
            return table_data, confidence_metrics
            
        except Exception as e:
            logger.error(f"AI extraction failed: {filename} - {e}")
            raise
    
    async def _convert_to_csv(
        self,
        table_data: List[List[str]],
        filename: str,
        confidence_metrics: ConfidenceMetrics
    ) -> str:
        """Convert table data to CSV format."""
        
        try:
            if not table_data or len(table_data) == 0:
                logger.warning(f"No table data to convert: {filename}")
                return ""
            
            # Detect if first row is header (basic heuristic)
            has_header = len(table_data) > 1  # Assume header if more than one row
            
            # Convert to CSV
            csv_content = table_to_csv(table_data, has_header, filename)
            
            # Validate CSV
            is_valid, issues = validate_csv(csv_content)
            
            if not is_valid:
                logger.warning(f"CSV validation issues for {filename}: {issues}")
                # Continue anyway, as minor issues may be acceptable
            
            return csv_content
            
        except Exception as e:
            logger.error(f"CSV conversion failed: {filename} - {e}")
            raise
    
    def _analyze_table_structure(
        self,
        table_data: List[List[str]],
        confidence_metrics: ConfidenceMetrics
    ) -> TableStructure:
        """Analyze table structure and properties."""
        
        if not table_data or len(table_data) == 0:
            return TableStructure(
                rows=0,
                columns=0,
                has_header=False,
                merged_cells=0,
                multi_page=False
            )
        
        rows = len(table_data)
        columns = len(table_data[0]) if table_data else 0
        
        # Basic heuristics for structure analysis
        has_header = rows > 1  # Assume header if more than one row
        
        # Count potential merged cells (empty cells adjacent to filled ones)
        merged_cells = 0
        for i, row in enumerate(table_data):
            for j, cell in enumerate(row):
                if not cell.strip() and j > 0 and row[j-1].strip():
                    merged_cells += 1
        
        return TableStructure(
            rows=rows,
            columns=columns,
            has_header=has_header,
            merged_cells=merged_cells,
            multi_page=False  # TODO: Implement multi-page detection
        )
    
    def _detect_document_type(
        self, 
        filename: str, 
        content_type: Optional[str]
    ) -> DocumentType:
        """Detect document type from filename and content type."""
        
        detected_type = DocumentProcessorFactory.detect_document_type(filename, content_type)
        
        if detected_type is None:
            raise ValueError(f"Unsupported document type: {filename}")
        
        return detected_type


# Global extraction service instance
extraction_service = ExtractionService()


async def extract_document(
    file_data: bytes,
    filename: str,
    content_type: Optional[str] = None,
    preferred_service: Optional[AIService] = None
) -> ExtractionResult:
    """Extract tables from document and convert to CSV."""
    return await extraction_service.extract_tables_from_document(
        file_data, filename, content_type, preferred_service
    )