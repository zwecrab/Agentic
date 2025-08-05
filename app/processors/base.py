"""
Base classes for document processors.
"""

from abc import ABC, abstractmethod
from typing import BinaryIO, List, Tuple, Union

from app.core.logging import get_logger
from app.models.document import ConfidenceMetrics, DocumentType

logger = get_logger(__name__)


class DocumentProcessorError(Exception):
    """Base exception for document processing errors."""
    
    def __init__(self, message: str, document_type: str, recoverable: bool = True):
        super().__init__(message)
        self.document_type = document_type
        self.recoverable = recoverable


class UnsupportedFormatError(DocumentProcessorError):
    """Unsupported document format error."""
    
    def __init__(self, format_type: str):
        super().__init__(
            f"Unsupported document format: {format_type}",
            format_type,
            recoverable=False
        )


class CorruptedDocumentError(DocumentProcessorError):
    """Corrupted document error."""
    
    def __init__(self, document_type: str):
        super().__init__(
            f"Document appears to be corrupted or unreadable: {document_type}",
            document_type,
            recoverable=False
        )


class BaseDocumentProcessor(ABC):
    """Base class for document processors."""
    
    def __init__(self, document_type: DocumentType):
        self.document_type = document_type
        self.logger = get_logger(f"{__name__}.{self.__class__.__name__}")
    
    @abstractmethod
    async def extract_content(self, file_data: bytes, filename: str) -> Union[bytes, str]:
        """
        Extract content from document.
        
        Args:
            file_data: Raw file bytes
            filename: Original filename
            
        Returns:
            Extracted content (bytes for images, str for text)
        """
        pass
    
    @abstractmethod
    async def preprocess_for_ai(
        self, 
        content: Union[bytes, str], 
        filename: str
    ) -> Union[bytes, str]:
        """
        Preprocess content for optimal AI processing.
        
        Args:
            content: Extracted content
            filename: Original filename
            
        Returns:
            Preprocessed content optimized for AI
        """
        pass
    
    @abstractmethod
    def validate_document(self, file_data: bytes, filename: str) -> bool:
        """
        Validate that the document can be processed.
        
        Args:
            file_data: Raw file bytes
            filename: Original filename
            
        Returns:
            True if document is valid for processing
        """
        pass
    
    @abstractmethod
    def get_processing_hints(self, filename: str) -> dict:
        """
        Get processing hints for the AI service.
        
        Args:
            filename: Original filename
            
        Returns:
            Dictionary of processing hints
        """
        pass
    
    def _log_processing_step(self, step: str, filename: str, details: str = "") -> None:
        """Log a processing step."""
        self.logger.info(f"{step} - {filename} {details}".strip())
    
    def _handle_processing_error(self, error: Exception, filename: str) -> DocumentProcessorError:
        """Handle and convert processing errors."""
        error_msg = str(error)
        
        if "corrupted" in error_msg.lower() or "invalid" in error_msg.lower():
            return CorruptedDocumentError(self.document_type.value)
        elif "unsupported" in error_msg.lower() or "format" in error_msg.lower():
            return UnsupportedFormatError(self.document_type.value)
        else:
            return DocumentProcessorError(
                f"Processing error for {filename}: {error_msg}",
                self.document_type.value
            )