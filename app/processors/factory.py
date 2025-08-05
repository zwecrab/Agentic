"""
Document processor factory for creating appropriate processors based on file type.
"""

from typing import Optional

from app.core.logging import get_logger
from app.models.document import DocumentType
from app.processors.base import BaseDocumentProcessor, UnsupportedFormatError
from app.processors.image_processor import PDFProcessor, PNGProcessor
from app.processors.text_processor import DOCXProcessor, XLSXProcessor

logger = get_logger(__name__)


class DocumentProcessorFactory:
    """Factory for creating document processors."""
    
    _processors = {
        DocumentType.PNG: PNGProcessor,
        DocumentType.PDF: PDFProcessor,
        DocumentType.DOCX: DOCXProcessor,
        DocumentType.XLSX: XLSXProcessor,
    }
    
    @classmethod
    def create_processor(
        self, 
        document_type: DocumentType
    ) -> BaseDocumentProcessor:
        """
        Create appropriate processor for document type.
        
        Args:
            document_type: Type of document to process
            
        Returns:
            Document processor instance
            
        Raises:
            UnsupportedFormatError: If document type is not supported
        """
        
        if document_type not in self._processors:
            logger.error(f"Unsupported document type: {document_type}")
            raise UnsupportedFormatError(document_type.value)
        
        processor_class = self._processors[document_type]
        processor = processor_class()
        
        logger.info(f"Created processor for {document_type.value}: {processor_class.__name__}")
        
        return processor
    
    @classmethod
    def get_supported_types(cls) -> list[DocumentType]:
        """Get list of supported document types."""
        return list(cls._processors.keys())
    
    @classmethod
    def detect_document_type(cls, filename: str, content_type: str = None) -> Optional[DocumentType]:
        """
        Detect document type from filename and content type.
        
        Args:
            filename: Name of the file
            content_type: MIME content type (optional)
            
        Returns:
            Detected document type or None if unknown
        """
        
        filename_lower = filename.lower()
        
        # Check by file extension
        if filename_lower.endswith('.png'):
            return DocumentType.PNG
        elif filename_lower.endswith('.pdf'):
            return DocumentType.PDF
        elif filename_lower.endswith('.docx'):
            return DocumentType.DOCX
        elif filename_lower.endswith('.xlsx'):
            return DocumentType.XLSX
        
        # Check by content type if available
        if content_type:
            content_type_lower = content_type.lower()
            
            if 'png' in content_type_lower:
                return DocumentType.PNG
            elif 'pdf' in content_type_lower:
                return DocumentType.PDF
            elif 'wordprocessingml' in content_type_lower or 'msword' in content_type_lower:
                return DocumentType.DOCX
            elif 'spreadsheetml' in content_type_lower or 'excel' in content_type_lower:
                return DocumentType.XLSX
        
        logger.warning(f"Could not detect document type for: {filename} (content_type: {content_type})")
        return None
    
    @classmethod
    def is_supported_file(cls, filename: str, content_type: str = None) -> bool:
        """
        Check if file is supported for processing.
        
        Args:
            filename: Name of the file
            content_type: MIME content type (optional)
            
        Returns:
            True if file is supported
        """
        
        detected_type = cls.detect_document_type(filename, content_type)
        return detected_type is not None


# Convenience function
def create_processor_for_file(filename: str, content_type: str = None) -> BaseDocumentProcessor:
    """
    Create processor for a specific file.
    
    Args:
        filename: Name of the file
        content_type: MIME content type (optional)
        
    Returns:
        Document processor instance
        
    Raises:
        UnsupportedFormatError: If file type is not supported
    """
    
    document_type = DocumentProcessorFactory.detect_document_type(filename, content_type)
    
    if document_type is None:
        raise UnsupportedFormatError(f"Unknown file type: {filename}")
    
    return DocumentProcessorFactory.create_processor(document_type)