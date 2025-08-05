"""
Google Gemini AI service implementation for document processing.

This is the primary AI service that must always be available for the system to function.
"""

import asyncio
import json
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import google.generativeai as genai
from google.generativeai.types import HarmBlockThreshold, HarmCategory
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.core.config import get_settings
from app.core.logging import get_logger, log_api_call
from app.models.document import AIService, ConfidenceMetrics
from app.services.base import (
    AIServiceError,
    AuthenticationError,
    BaseAIService,
    RateLimitError,
    ServiceUnavailableError,
)

logger = get_logger(__name__)
settings = get_settings()


class GeminiService(BaseAIService):
    """Google Gemini AI service implementation."""
    
    def __init__(self, api_key: str):
        super().__init__(api_key, "Gemini")
        
        # Configure Gemini
        genai.configure(api_key=api_key)
        
        # Initialize models
        self.text_model = genai.GenerativeModel('gemini-1.5-pro')
        self.vision_model = genai.GenerativeModel('gemini-1.5-pro-vision')
        
        # Safety settings for more reliable processing
        self.safety_settings = {
            HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
            HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
            HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
            HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE,
        }
        
        # Generation config for structured output
        self.generation_config = {
            'temperature': 0.1,  # Low temperature for consistent results
            'top_p': 0.8,
            'top_k': 40,
            'max_output_tokens': 8192,
        }
        
        logger.info("Gemini service initialized successfully")
    
    @property
    def service_type(self) -> AIService:
        """Get the service type enum."""
        return AIService.GEMINI
    
    async def extract_table_from_image(
        self, 
        image_data: bytes, 
        filename: str
    ) -> Tuple[List[List[str]], ConfidenceMetrics]:
        """Extract table data from image using Gemini Vision."""
        
        start_time = time.time()
        
        try:
            await self._rate_limit_check(1.0)  # 1 second between requests
            
            # Create image part for Gemini
            image_part = {
                "mime_type": "image/png" if filename.lower().endswith('.png') else "image/jpeg",
                "data": image_data
            }
            
            # Construct prompt for table extraction
            prompt = self._create_image_extraction_prompt(filename)
            
            # Make API call
            response = await self._make_vision_api_call(prompt, image_part)
            
            # Process response
            table_data, confidence_metrics = self._process_extraction_response(
                response, start_time, "image"
            )
            
            log_api_call("gemini", "extract_table_from_image", time.time() - start_time, True)
            return table_data, confidence_metrics
            
        except Exception as e:
            duration = time.time() - start_time
            log_api_call("gemini", "extract_table_from_image", duration, False)
            raise self._handle_api_error(e)
    
    async def extract_table_from_text(
        self, 
        text_content: str, 
        filename: str
    ) -> Tuple[List[List[str]], ConfidenceMetrics]:
        """Extract table data from text content using Gemini."""
        
        start_time = time.time()
        
        try:
            await self._rate_limit_check(1.0)
            
            # Construct prompt for text extraction
            prompt = self._create_text_extraction_prompt(text_content, filename)
            
            # Make API call
            response = await self._make_text_api_call(prompt)
            
            # Process response
            table_data, confidence_metrics = self._process_extraction_response(
                response, start_time, "text"
            )
            
            log_api_call("gemini", "extract_table_from_text", time.time() - start_time, True)
            return table_data, confidence_metrics
            
        except Exception as e:
            duration = time.time() - start_time
            log_api_call("gemini", "extract_table_from_text", duration, False)
            raise self._handle_api_error(e)
    
    async def validate_extraction(
        self, 
        table_data: List[List[str]], 
        original_content: Union[bytes, str]
    ) -> ConfidenceMetrics:
        """Validate extraction quality using Gemini."""
        
        start_time = time.time()
        
        try:
            await self._rate_limit_check(1.0)
            
            # Create validation prompt
            prompt = self._create_validation_prompt(table_data)
            
            # Make API call
            response = await self._make_text_api_call(prompt)
            
            # Process validation response
            confidence_metrics = self._process_validation_response(response)
            
            log_api_call("gemini", "validate_extraction", time.time() - start_time, True)
            return confidence_metrics
            
        except Exception as e:
            duration = time.time() - start_time
            log_api_call("gemini", "validate_extraction", duration, False)
            
            # Return default confidence metrics if validation fails
            logger.warning(f"Validation failed, using default metrics: {e}")
            return ConfidenceMetrics(
                overall_confidence=60.0,
                structure_confidence=60.0,
                content_confidence=60.0,
                ocr_quality=None
            )
    
    async def is_available(self) -> bool:
        """Check if Gemini service is available."""
        try:
            # Simple test call
            test_prompt = "Hello, please respond with 'OK'"
            response = await self._make_text_api_call(test_prompt)
            
            return response and len(response.strip()) > 0
            
        except Exception as e:
            logger.error(f"Gemini service availability check failed: {e}")
            return False
    
    @retry(
        retry=retry_if_exception_type((RateLimitError, ServiceUnavailableError)),
        stop=stop_after_attempt(settings.max_retries),
        wait=wait_exponential(multiplier=settings.retry_delay_seconds, max=60)
    )
    async def _make_vision_api_call(self, prompt: str, image_part: Dict[str, Any]) -> str:
        """Make API call to Gemini Vision model with retry logic."""
        
        try:
            # Use asyncio to run the synchronous call
            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                None,
                lambda: self.vision_model.generate_content(
                    [prompt, image_part],
                    generation_config=self.generation_config,
                    safety_settings=self.safety_settings
                )
            )
            
            if response.text:
                return response.text
            else:
                raise AIServiceError("Empty response from Gemini Vision", "gemini")
                
        except Exception as e:
            raise self._handle_api_error(e)
    
    @retry(
        retry=retry_if_exception_type((RateLimitError, ServiceUnavailableError)),
        stop=stop_after_attempt(settings.max_retries),
        wait=wait_exponential(multiplier=settings.retry_delay_seconds, max=60)
    )
    async def _make_text_api_call(self, prompt: str) -> str:
        """Make API call to Gemini text model with retry logic."""
        
        try:
            # Use asyncio to run the synchronous call
            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                None,
                lambda: self.text_model.generate_content(
                    prompt,
                    generation_config=self.generation_config,
                    safety_settings=self.safety_settings
                )
            )
            
            if response.text:
                return response.text
            else:
                raise AIServiceError("Empty response from Gemini", "gemini")
                
        except Exception as e:
            raise self._handle_api_error(e)
    
    def _create_image_extraction_prompt(self, filename: str) -> str:
        """Create prompt for image-based table extraction."""
        
        return f"""
You are an expert document processor specializing in table extraction. Please analyze the image of document "{filename}" and extract all tabular data you can find.

TASK: Extract all tables from this document image and convert them to structured data.

REQUIREMENTS:
1. Identify ALL tables in the document, no matter how they are formatted
2. Preserve the original table structure as much as possible
3. Handle merged cells by repeating content appropriately
4. Detect and preserve header rows
5. Extract all text content from cells, including numbers, dates, and formatted text
6. For multi-page tables, indicate continuation

OUTPUT FORMAT: Provide your response as a JSON object with this exact structure:
{{
    "tables": [
        {{
            "table_index": 1,
            "has_header": true,
            "rows": [
                ["Header 1", "Header 2", "Header 3"],
                ["Row 1 Col 1", "Row 1 Col 2", "Row 1 Col 3"],
                ["Row 2 Col 1", "Row 2 Col 2", "Row 2 Col 3"]
            ],
            "confidence": 85,
            "notes": "Any relevant observations about this table"
        }}
    ],
    "overall_confidence": 85,
    "structure_quality": 90,
    "content_quality": 80,
    "ocr_quality": 85,
    "warnings": ["Any warnings or issues encountered"]
}}

IMPORTANT:
- Always return valid JSON
- Use confidence scores from 0-100
- Include empty cells as empty strings ""
- If no tables found, return empty tables array but still provide confidence scores
- Be thorough - extract even partially visible or damaged tables
"""
    
    def _create_text_extraction_prompt(self, text_content: str, filename: str) -> str:
        """Create prompt for text-based table extraction."""
        
        # Limit content to avoid token limits
        limited_content = text_content[:8000]
        return f"""
You are an expert document processor specializing in table extraction from text content. Please analyze the text content from document "{filename}" and extract all tabular data.

DOCUMENT TEXT CONTENT:
{limited_content}

TASK: Extract all tables from this text content and convert them to structured data.

REQUIREMENTS:
1. Identify ALL tabular structures in the text, including:
   - Traditional tables with clear rows/columns
   - Lists that represent tabular data
   - Key-value pairs that form tables
   - Data organized in columns or grids
2. Preserve logical structure and relationships
3. Handle various text formatting (spaces, tabs, special characters)
4. Detect and preserve header information
5. Clean up text while preserving meaning

OUTPUT FORMAT: Provide your response as a JSON object with this exact structure:
{{
    "tables": [
        {{
            "table_index": 1,
            "has_header": true,
            "rows": [
                ["Header 1", "Header 2", "Header 3"],
                ["Row 1 Col 1", "Row 1 Col 2", "Row 1 Col 3"],
                ["Row 2 Col 1", "Row 2 Col 2", "Row 2 Col 3"]
            ],
            "confidence": 85,
            "notes": "Any relevant observations about this table"
        }}
    ],
    "overall_confidence": 85,
    "structure_quality": 90,
    "content_quality": 85,
    "ocr_quality": null,
    "warnings": ["Any warnings or issues encountered"]
}}

IMPORTANT:
- Always return valid JSON
- Use confidence scores from 0-100
- Include empty cells as empty strings ""
- If no tables found, return empty tables array but still provide confidence scores
- Clean up formatting artifacts while preserving content meaning
"""
    
    def _create_validation_prompt(self, table_data: List[List[str]]) -> str:
        """Create prompt for extraction validation."""
        
        # Convert table data to string representation for analysis
        table_str = "\n".join(["\t".join(row) for row in table_data[:20]])  # Limit to first 20 rows
        
        return f"""
You are a quality assurance expert for table extraction. Please analyze the extracted table data and provide quality metrics.

EXTRACTED TABLE DATA:
{table_str}

TASK: Evaluate the quality of this extracted table data across multiple dimensions.

EVALUATION CRITERIA:
1. STRUCTURE QUALITY (0-100): How well is the table structure preserved?
   - Consistent number of columns
   - Proper row alignment
   - Header detection accuracy
   
2. CONTENT QUALITY (0-100): How accurate is the extracted content?
   - Text clarity and completeness
   - Data type consistency
   - Missing or corrupted data

3. OVERALL CONFIDENCE (0-100): Overall assessment of extraction success
   - Combines structure and content quality
   - Considers completeness and usability

OUTPUT FORMAT: Provide your response as a JSON object:
{{
    "overall_confidence": 85,
    "structure_confidence": 90,
    "content_confidence": 80,
    "analysis": {{
        "strengths": ["What was extracted well"],
        "weaknesses": ["What could be improved"],
        "recommendations": ["Suggestions for improvement"]
    }},
    "quality_indicators": {{
        "consistent_columns": true,
        "has_header": true,
        "complete_data": 85,
        "data_consistency": 90
    }}
}}

IMPORTANT:
- Be objective and realistic in scoring
- Consider the practical usability of the extracted data
- Provide actionable feedback in analysis
"""
    
    def _process_extraction_response(
        self, 
        response_text: str, 
        start_time: float, 
        extraction_type: str
    ) -> Tuple[List[List[str]], ConfidenceMetrics]:
        """Process Gemini's extraction response."""
        
        try:
            # Try to parse JSON response
            response_data = json.loads(response_text)
            
            # Extract table data
            tables = response_data.get('tables', [])
            if not tables:
                logger.warning("No tables found in response")
                return [], ConfidenceMetrics(
                    overall_confidence=0.0,
                    structure_confidence=0.0,
                    content_confidence=0.0,
                    ocr_quality=response_data.get('ocr_quality')
                )
            
            # Use the first table (primary table)
            primary_table = tables[0]
            table_data = primary_table.get('rows', [])
            
            # Create confidence metrics
            confidence_metrics = ConfidenceMetrics(
                overall_confidence=float(response_data.get('overall_confidence', 50.0)),
                structure_confidence=float(response_data.get('structure_quality', 50.0)),
                content_confidence=float(response_data.get('content_quality', 50.0)),
                ocr_quality=response_data.get('ocr_quality')
            )
            
            logger.info(
                f"Table extraction completed: {len(table_data)} rows, "
                f"{confidence_metrics.overall_confidence:.1f}% confidence"
            )
            
            return table_data, confidence_metrics
            
        except json.JSONDecodeError:
            # Fallback: try to extract table data from non-JSON response
            logger.warning("Response is not valid JSON, attempting fallback parsing")
            return self._fallback_parse_response(response_text, extraction_type)
        
        except Exception as e:
            logger.error(f"Error processing extraction response: {e}")
            raise AIServiceError(f"Failed to process extraction response: {e}", "gemini")
    
    def _process_validation_response(self, response_text: str) -> ConfidenceMetrics:
        """Process Gemini's validation response."""
        
        try:
            response_data = json.loads(response_text)
            
            return ConfidenceMetrics(
                overall_confidence=float(response_data.get('overall_confidence', 50.0)),
                structure_confidence=float(response_data.get('structure_confidence', 50.0)),
                content_confidence=float(response_data.get('content_confidence', 50.0)),
                ocr_quality=None  # Not applicable for validation
            )
            
        except json.JSONDecodeError:
            logger.warning("Validation response is not valid JSON, using default metrics")
            return ConfidenceMetrics(
                overall_confidence=60.0,
                structure_confidence=60.0,
                content_confidence=60.0,
                ocr_quality=None
            )
    
    def _fallback_parse_response(
        self, 
        response_text: str, 
        extraction_type: str
    ) -> Tuple[List[List[str]], ConfidenceMetrics]:
        """Fallback parsing when JSON parsing fails."""
        
        logger.info("Attempting to parse non-JSON response as structured text")
        
        # Simple heuristic parsing
        lines = response_text.strip().split('\n')
        table_data = []
        
        for line in lines:
            line = line.strip()
            if line and not line.startswith('#') and not line.startswith('//'):
                # Try to detect tabular structure
                if '\t' in line:
                    row = [cell.strip() for cell in line.split('\t')]
                elif '|' in line and line.count('|') >= 2:
                    row = [cell.strip() for cell in line.split('|')[1:-1]]
                elif ',' in line and line.count(',') >= 1:
                    row = [cell.strip() for cell in line.split(',')]
                else:
                    continue
                
                if len(row) > 1:  # Must have at least 2 columns
                    table_data.append(row)
        
        # Calculate confidence based on fallback success
        confidence = 30.0 if table_data else 0.0
        if len(table_data) > 1:
            confidence = min(60.0, 30.0 + len(table_data) * 2)
        
        confidence_metrics = ConfidenceMetrics(
            overall_confidence=confidence,
            structure_confidence=confidence * 0.8,
            content_confidence=confidence * 0.9,
            ocr_quality=confidence if extraction_type == "image" else None
        )
        
        logger.info(f"Fallback parsing extracted {len(table_data)} rows")
        return table_data, confidence_metrics
    
    def _handle_api_error(self, error: Exception) -> AIServiceError:
        """Convert various API errors to standardized AI service errors."""
        
        error_str = str(error).lower()
        
        if "api key" in error_str or "authentication" in error_str:
            return AuthenticationError("gemini")
        elif "rate limit" in error_str or "quota" in error_str:
            return RateLimitError("gemini")
        elif "unavailable" in error_str or "timeout" in error_str:
            return ServiceUnavailableError("gemini")
        else:
            return AIServiceError(f"Gemini API error: {error}", "gemini")


async def create_gemini_service() -> Optional[GeminiService]:
    """Create and validate Gemini service instance."""
    
    try:
        if not settings.gemini_api_key:
            logger.error("Gemini API key is not configured")
            return None
        
        service = GeminiService(settings.gemini_api_key)
        
        # Test availability
        if await service.is_available():
            logger.info("Gemini service created and validated successfully")
            return service
        else:
            logger.error("Gemini service is not available")
            return None
            
    except Exception as e:
        logger.error(f"Failed to create Gemini service: {e}")
        return None