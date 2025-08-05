"""
Image document processor for PNG and PDF files.

Handles image preprocessing and optimization for Gemini Vision API.
"""

import io
from typing import Union

from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from app.core.config import get_settings
from app.models.document import DocumentType
from app.processors.base import BaseDocumentProcessor, CorruptedDocumentError

settings = get_settings()


class ImageDocumentProcessor(BaseDocumentProcessor):
    """Processor for PNG and PDF image files."""
    
    def __init__(self, document_type: DocumentType):
        super().__init__(document_type)
        
        # Image processing settings
        self.max_dimension = 2048  # Max width/height for optimal processing
        self.quality_threshold = 0.7  # Minimum image quality score
        
    async def extract_content(self, file_data: bytes, filename: str) -> bytes:
        """Extract image content from file data."""
        
        self._log_processing_step("Extracting image content", filename)
        
        try:
            if self.document_type == DocumentType.PDF:
                # For PDF, extract first page as image
                return await self._extract_pdf_image(file_data, filename)
            else:
                # For PNG, validate and return as-is
                self._validate_image(file_data, filename)
                return file_data
                
        except Exception as e:
            raise self._handle_processing_error(e, filename)
    
    async def preprocess_for_ai(self, content: bytes, filename: str) -> bytes:
        """Preprocess image for optimal AI processing."""
        
        self._log_processing_step("Preprocessing image for AI", filename)
        
        try:
            # Load image
            image = Image.open(io.BytesIO(content))
            
            # Apply preprocessing steps
            processed_image = await self._enhance_image_quality(image)
            processed_image = await self._optimize_for_ai(processed_image)
            
            # Convert back to bytes
            output_buffer = io.BytesIO()
            processed_image.save(output_buffer, format='PNG', optimize=True)
            
            processed_bytes = output_buffer.getvalue()
            
            self._log_processing_step(
                "Image preprocessing complete", 
                filename,
                f"({len(content)} -> {len(processed_bytes)} bytes)"
            )
            
            return processed_bytes
            
        except Exception as e:
            self.logger.warning(f"Image preprocessing failed for {filename}: {e}")
            # Return original content if preprocessing fails
            return content
    
    def validate_document(self, file_data: bytes, filename: str) -> bool:
        """Validate image document."""
        
        try:
            if self.document_type == DocumentType.PDF:
                return self._validate_pdf(file_data)
            else:
                return self._validate_image(file_data, filename)
        except Exception:
            return False
    
    def get_processing_hints(self, filename: str) -> dict:
        """Get processing hints for AI service."""
        
        hints = {
            "content_type": "image",
            "document_type": self.document_type.value,
            "expected_elements": ["tables", "text", "structured_data"],
            "processing_notes": []
        }
        
        # Add document-type specific hints
        if self.document_type == DocumentType.PDF:
            hints["processing_notes"].extend([
                "Extracted from PDF first page",
                "May contain complex layouts",
                "Check for multi-column content"
            ])
        else:
            hints["processing_notes"].extend([
                "Direct image processing",
                "May be scanned document",
                "Check for image quality issues"
            ])
        
        return hints
    
    async def _extract_pdf_image(self, pdf_data: bytes, filename: str) -> bytes:
        """Extract first page of PDF as image."""
        
        try:
            import fitz  # PyMuPDF
            
            # Open PDF
            doc = fitz.open(stream=pdf_data, filetype="pdf")
            
            if len(doc) == 0:
                raise CorruptedDocumentError("pdf")
            
            # Get first page
            page = doc[0]
            
            # Render page as image with high resolution
            mat = fitz.Matrix(2.0, 2.0)  # 2x zoom for better quality
            pix = page.get_pixmap(matrix=mat)
            
            # Convert to PNG bytes
            img_data = pix.tobytes("png")
            
            doc.close()
            
            self._log_processing_step(
                "PDF page extracted", 
                filename,
                f"(page 1, {len(img_data)} bytes)"
            )
            
            return img_data
            
        except ImportError:
            raise DocumentProcessorError(
                "PyMuPDF not available for PDF processing",
                "pdf"
            )
        except Exception as e:
            raise CorruptedDocumentError("pdf")
    
    def _validate_pdf(self, pdf_data: bytes) -> bool:
        """Validate PDF document."""
        
        try:
            import fitz
            
            doc = fitz.open(stream=pdf_data, filetype="pdf")
            valid = len(doc) > 0
            doc.close()
            
            return valid
            
        except ImportError:
            self.logger.error("PyMuPDF not available for PDF validation")
            return False
        except Exception as e:
            self.logger.warning(f"PDF validation failed: {e}")
            return False
    
    def _validate_image(self, image_data: bytes, filename: str) -> bool:
        """Validate image file."""
        
        try:
            image = Image.open(io.BytesIO(image_data))
            
            # Check basic image properties
            if image.size[0] < 100 or image.size[1] < 100:
                self.logger.warning(f"Image {filename} is very small: {image.size}")
                return False
            
            if image.size[0] > 10000 or image.size[1] > 10000:
                self.logger.warning(f"Image {filename} is very large: {image.size}")
                # Still valid, but may need resizing
            
            return True
            
        except Exception as e:
            self.logger.error(f"Image validation failed for {filename}: {e}")
            return False
    
    async def _enhance_image_quality(self, image: Image.Image) -> Image.Image:
        """Enhance image quality for better OCR."""
        
        try:
            # Convert to RGB if needed
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Auto-orient image
            image = ImageOps.exif_transpose(image)
            
            # Enhance contrast for better text recognition
            enhancer = ImageEnhance.Contrast(image)
            image = enhancer.enhance(1.2)  # Slight contrast boost
            
            # Enhance sharpness
            enhancer = ImageEnhance.Sharpness(image)
            image = enhancer.enhance(1.1)  # Slight sharpness boost
            
            # Apply slight denoising
            image = image.filter(ImageFilter.SMOOTH_MORE)
            
            return image
            
        except Exception as e:
            self.logger.warning(f"Image enhancement failed: {e}")
            return image
    
    async def _optimize_for_ai(self, image: Image.Image) -> Image.Image:
        """Optimize image dimensions and quality for AI processing."""
        
        try:
            # Resize if too large
            width, height = image.size
            max_dim = self.max_dimension
            
            if width > max_dim or height > max_dim:
                # Calculate new dimensions maintaining aspect ratio
                if width > height:
                    new_width = max_dim
                    new_height = int((height * max_dim) / width)
                else:
                    new_height = max_dim
                    new_width = int((width * max_dim) / height)
                
                image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
                
                self.logger.info(
                    f"Image resized from {width}x{height} to {new_width}x{new_height}"
                )
            
            return image
            
        except Exception as e:
            self.logger.warning(f"Image optimization failed: {e}")
            return image


class PNGProcessor(ImageDocumentProcessor):
    """Processor specifically for PNG files."""
    
    def __init__(self):
        super().__init__(DocumentType.PNG)


class PDFProcessor(ImageDocumentProcessor):
    """Processor specifically for PDF files."""
    
    def __init__(self):
        super().__init__(DocumentType.PDF)