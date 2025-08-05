"""
Base classes and interfaces for AI service integration.
"""

import time
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple, Union

from app.core.logging import get_logger
from app.models.document import AIService, ConfidenceMetrics

logger = get_logger(__name__)


class AIServiceError(Exception):
    """Base exception for AI service errors."""
    
    def __init__(self, message: str, service: str, retryable: bool = True):
        super().__init__(message)
        self.service = service
        self.retryable = retryable


class RateLimitError(AIServiceError):
    """Rate limit exceeded error."""
    
    def __init__(self, service: str, retry_after: Optional[int] = None):
        super().__init__(f"Rate limit exceeded for {service}", service, retryable=True)
        self.retry_after = retry_after


class AuthenticationError(AIServiceError):
    """Authentication error."""
    
    def __init__(self, service: str):
        super().__init__(f"Authentication failed for {service}", service, retryable=False)


class ServiceUnavailableError(AIServiceError):
    """Service unavailable error."""
    
    def __init__(self, service: str):
        super().__init__(f"{service} service is unavailable", service, retryable=True)


class BaseAIService(ABC):
    """Base class for AI service implementations."""
    
    def __init__(self, api_key: str, service_name: str):
        self.api_key = api_key
        self.service_name = service_name
        self._last_request_time = 0.0
        
    @property
    @abstractmethod
    def service_type(self) -> AIService:
        """Get the service type enum."""
        pass
    
    @abstractmethod
    async def extract_table_from_image(
        self, 
        image_data: bytes, 
        filename: str
    ) -> Tuple[List[List[str]], ConfidenceMetrics]:
        """
        Extract table data from image (PNG/PDF).
        
        Args:
            image_data: Raw image bytes
            filename: Original filename for context
            
        Returns:
            Tuple of (table_data, confidence_metrics)
        """
        pass
    
    @abstractmethod
    async def extract_table_from_text(
        self, 
        text_content: str, 
        filename: str
    ) -> Tuple[List[List[str]], ConfidenceMetrics]:
        """
        Extract table data from text content (DOCX).
        
        Args:
            text_content: Raw text content
            filename: Original filename for context
            
        Returns:
            Tuple of (table_data, confidence_metrics)
        """
        pass
    
    @abstractmethod
    async def validate_extraction(
        self, 
        table_data: List[List[str]], 
        original_content: Union[bytes, str]
    ) -> ConfidenceMetrics:
        """
        Validate and score extraction quality.
        
        Args:
            table_data: Extracted table data
            original_content: Original document content for comparison
            
        Returns:
            Confidence metrics for the extraction
        """
        pass
    
    @abstractmethod
    async def is_available(self) -> bool:
        """Check if the service is available and properly configured."""
        pass
    
    async def _rate_limit_check(self, min_interval: float = 1.0) -> None:
        """Enforce rate limiting between requests."""
        current_time = time.time()
        time_since_last = current_time - self._last_request_time
        
        if time_since_last < min_interval:
            sleep_time = min_interval - time_since_last
            logger.info(f"Rate limiting: sleeping for {sleep_time:.2f}s")
            await asyncio.sleep(sleep_time)
        
        self._last_request_time = time.time()
    
    def _extract_confidence_from_response(self, response_data: Dict[str, Any]) -> float:
        """
        Extract confidence score from service response.
        This is a fallback method that can be overridden by specific services.
        """
        # Default confidence calculation based on response structure
        if not response_data:
            return 0.0
        
        # Look for explicit confidence indicators
        confidence_keys = ['confidence', 'score', 'probability', 'certainty']
        for key in confidence_keys:
            if key in response_data and isinstance(response_data[key], (int, float)):
                return min(100.0, max(0.0, float(response_data[key]) * 100))
        
        # Fallback: estimate based on response completeness
        if 'table_data' in response_data:
            table_data = response_data['table_data']
            if isinstance(table_data, list) and len(table_data) > 0:
                # Higher confidence for more complete data
                non_empty_cells = sum(
                    1 for row in table_data 
                    for cell in row 
                    if isinstance(cell, str) and cell.strip()
                )
                total_cells = sum(len(row) for row in table_data)
                
                if total_cells > 0:
                    completeness = non_empty_cells / total_cells
                    return min(95.0, completeness * 100)  # Cap at 95% for estimation
        
        return 50.0  # Default moderate confidence


import asyncio