"""
Batch processing service for handling multiple documents with Gemini rate limiting.

This service manages batch document processing while respecting API rate limits
and providing progress tracking and error handling.
"""

import asyncio
import time
import uuid
from typing import Dict, List, Optional, Tuple

from app.core.config import get_settings
from app.core.logging import get_logger
from app.models.document import (
    AIService,
    BatchProcessingRequest,
    BatchProcessingResult,
    ExtractionResult,
    QualityLevel,
)
from app.services.extraction_service import extract_document

logger = get_logger(__name__)
settings = get_settings()


class BatchProcessingService:
    """Service for batch document processing with rate limiting."""
    
    def __init__(self):
        self.active_batches: Dict[str, Dict] = {}
        self.rate_limiter = AsyncRateLimiter(
            requests_per_minute=settings.gemini_requests_per_minute,
            concurrent_limit=settings.gemini_concurrent_requests
        )
    
    async def process_batch(
        self,
        documents: List[Tuple[bytes, str, Optional[str]]],  # (file_data, filename, content_type)
        preferred_service: Optional[AIService] = None,
        quality_threshold: Optional[float] = None
    ) -> BatchProcessingResult:
        """
        Process a batch of documents.
        
        Args:
            documents: List of (file_data, filename, content_type) tuples
            preferred_service: Preferred AI service to use
            quality_threshold: Minimum quality threshold for success
            
        Returns:
            Batch processing result with individual extraction results
        """
        
        batch_id = str(uuid.uuid4())
        start_time = time.time()
        
        logger.info(f"Starting batch processing: {batch_id} ({len(documents)} documents)")
        
        # Initialize batch tracking
        self.active_batches[batch_id] = {
            'total_documents': len(documents),
            'processed': 0,
            'successful': 0,
            'failed': 0,
            'start_time': start_time,
            'status': 'processing'
        }
        
        try:
            # Process documents with rate limiting
            results = await self._process_documents_with_rate_limiting(
                documents, preferred_service, batch_id
            )
            
            # Calculate batch statistics
            processing_time = time.time() - start_time
            successful_count = sum(1 for result in results if result.is_successful)
            failed_count = len(results) - successful_count
            
            # Calculate quality statistics
            quality_stats = self._calculate_quality_statistics(results, quality_threshold)
            
            # Create batch result
            batch_result = BatchProcessingResult(
                batch_id=batch_id,
                total_documents=len(documents),
                successful_extractions=successful_count,
                failed_extractions=failed_count,
                processing_time_seconds=processing_time,
                results=results,
                average_confidence=quality_stats['average_confidence'],
                high_quality_count=quality_stats['high_quality_count'],
                needs_review_count=quality_stats['needs_review_count']
            )
            
            # Update batch tracking
            self.active_batches[batch_id]['status'] = 'completed'
            
            logger.info(
                f"Batch processing completed: {batch_id} "
                f"({successful_count}/{len(documents)} successful, "
                f"{processing_time:.1f}s total)"
            )
            
            return batch_result
            
        except Exception as e:
            logger.error(f"Batch processing failed: {batch_id} - {e}")
            
            # Update batch tracking
            self.active_batches[batch_id]['status'] = 'failed'
            
            # Return partial results if any
            processing_time = time.time() - start_time
            return BatchProcessingResult(
                batch_id=batch_id,
                total_documents=len(documents),
                successful_extractions=0,
                failed_extractions=len(documents),
                processing_time_seconds=processing_time,
                results=[],
                average_confidence=0.0,
                high_quality_count=0,
                needs_review_count=0
            )
        
        finally:
            # Clean up batch tracking after some time
            asyncio.create_task(self._cleanup_batch_tracking(batch_id, delay=3600))
    
    async def get_batch_status(self, batch_id: str) -> Optional[Dict]:
        """Get status of an active batch."""
        return self.active_batches.get(batch_id)
    
    async def _process_documents_with_rate_limiting(
        self,
        documents: List[Tuple[bytes, str, Optional[str]]],
        preferred_service: Optional[AIService],
        batch_id: str
    ) -> List[ExtractionResult]:
        """Process documents with rate limiting and concurrency control."""
        
        results = []
        semaphore = asyncio.Semaphore(settings.gemini_concurrent_requests)
        
        async def process_single_document(doc_data: Tuple[bytes, str, Optional[str]], index: int) -> ExtractionResult:
            """Process a single document with rate limiting."""
            
            file_data, filename, content_type = doc_data
            
            async with semaphore:  # Limit concurrent requests
                try:
                    # Apply rate limiting
                    await self.rate_limiter.acquire()
                    
                    # Process document
                    result = await extract_document(
                        file_data, filename, content_type, preferred_service
                    )
                    
                    # Update batch tracking
                    self.active_batches[batch_id]['processed'] += 1
                    if result.is_successful:
                        self.active_batches[batch_id]['successful'] += 1
                    else:
                        self.active_batches[batch_id]['failed'] += 1
                    
                    logger.info(
                        f"Batch {batch_id}: processed {filename} "
                        f"({self.active_batches[batch_id]['processed']}/{self.active_batches[batch_id]['total_documents']})"
                    )
                    
                    return result
                    
                except Exception as e:
                    logger.error(f"Failed to process {filename} in batch {batch_id}: {e}")
                    
                    # Create failed result
                    from app.models.document import DocumentInfo, DocumentType, ProcessingStatus
                    
                    # Try to detect document type
                    try:
                        from app.processors.factory import DocumentProcessorFactory
                        doc_type = DocumentProcessorFactory.detect_document_type(filename, content_type)
                        if doc_type is None:
                            doc_type = DocumentType.PNG  # Default fallback
                    except:
                        doc_type = DocumentType.PNG
                    
                    failed_result = ExtractionResult(
                        document_info=DocumentInfo(
                            filename=filename,
                            file_size=len(file_data),
                            document_type=doc_type,
                            content_type=content_type or "application/octet-stream"
                        ),
                        processing_status=ProcessingStatus.FAILED,
                        error_message=str(e)
                    )
                    
                    # Update batch tracking
                    self.active_batches[batch_id]['processed'] += 1
                    self.active_batches[batch_id]['failed'] += 1
                    
                    return failed_result
        
        # Create tasks for all documents
        tasks = [
            process_single_document(doc, i) 
            for i, doc in enumerate(documents)
        ]
        
        # Process all documents concurrently (with semaphore limiting)
        results = await asyncio.gather(*tasks, return_exceptions=False)
        
        return results
    
    def _calculate_quality_statistics(
        self,
        results: List[ExtractionResult],
        quality_threshold: Optional[float]
    ) -> Dict:
        """Calculate quality statistics for batch results."""
        
        if not results:
            return {
                'average_confidence': 0.0,
                'high_quality_count': 0,
                'needs_review_count': 0
            }
        
        # Calculate average confidence
        confidence_scores = [
            result.confidence_metrics.overall_confidence
            for result in results
            if result.confidence_metrics and result.is_successful
        ]
        
        average_confidence = sum(confidence_scores) / len(confidence_scores) if confidence_scores else 0.0
        
        # Count quality levels
        high_quality_count = 0
        needs_review_count = 0
        
        for result in results:
            if result.confidence_metrics and result.is_successful:
                quality_level = result.confidence_metrics.quality_level
                
                if quality_level == QualityLevel.HIGH:
                    high_quality_count += 1
                elif quality_level in [QualityLevel.LOW, QualityLevel.FAILED]:
                    needs_review_count += 1
        
        return {
            'average_confidence': round(average_confidence, 1),
            'high_quality_count': high_quality_count,
            'needs_review_count': needs_review_count
        }
    
    async def _cleanup_batch_tracking(self, batch_id: str, delay: int = 3600) -> None:
        """Clean up batch tracking after delay."""
        await asyncio.sleep(delay)
        
        if batch_id in self.active_batches:
            del self.active_batches[batch_id]
            logger.info(f"Cleaned up batch tracking: {batch_id}")


class AsyncRateLimiter:
    """Async rate limiter for API calls."""
    
    def __init__(self, requests_per_minute: int, concurrent_limit: int = 5):
        self.requests_per_minute = requests_per_minute
        self.concurrent_limit = concurrent_limit
        self.min_interval = 60.0 / requests_per_minute  # Seconds between requests
        self.last_request_time = 0.0
        self.semaphore = asyncio.Semaphore(concurrent_limit)
        self._lock = asyncio.Lock()
    
    async def acquire(self) -> None:
        """Acquire permission to make a request."""
        async with self._lock:
            current_time = time.time()
            time_since_last = current_time - self.last_request_time
            
            if time_since_last < self.min_interval:
                sleep_time = self.min_interval - time_since_last
                logger.debug(f"Rate limiting: sleeping for {sleep_time:.2f}s")
                await asyncio.sleep(sleep_time)
            
            self.last_request_time = time.time()


# Global batch service instance
batch_service = BatchProcessingService()


async def process_document_batch(
    documents: List[Tuple[bytes, str, Optional[str]]],
    preferred_service: Optional[AIService] = None,
    quality_threshold: Optional[float] = None
) -> BatchProcessingResult:
    """Process a batch of documents."""
    return await batch_service.process_batch(documents, preferred_service, quality_threshold)


async def get_batch_status(batch_id: str) -> Optional[Dict]:
    """Get the status of a batch processing job."""
    return await batch_service.get_batch_status(batch_id)