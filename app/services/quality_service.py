"""
Quality assessment service for evaluating extraction results.

This service provides confidence scoring, quality metrics, and validation
using Gemini as the primary assessment engine.
"""

import re
from typing import Dict, List, Optional, Tuple

from app.core.config import get_settings
from app.core.logging import get_logger
from app.models.document import ConfidenceMetrics, ExtractionResult, QualityLevel
from app.utils.csv_utils import get_csv_info

logger = get_logger(__name__)
settings = get_settings()


class QualityAssessmentService:
    """Service for assessing extraction quality and confidence."""
    
    def __init__(self):
        self.confidence_thresholds = {
            "high": settings.high_quality_threshold,
            "medium": settings.review_confidence_threshold,
            "low": settings.min_confidence_threshold,
        }
    
    async def assess_extraction_quality(
        self,
        extraction_result: ExtractionResult,
        original_content: Optional[bytes] = None
    ) -> ConfidenceMetrics:
        """
        Comprehensive quality assessment of extraction result.
        
        Args:
            extraction_result: Complete extraction result
            original_content: Original document content for comparison
            
        Returns:
            Updated confidence metrics
        """
        
        if not extraction_result.is_successful:
            return ConfidenceMetrics(
                overall_confidence=0.0,
                structure_confidence=0.0,
                content_confidence=0.0,
                ocr_quality=None
            )
        
        try:
            # Multi-dimensional quality assessment
            structure_score = await self._assess_structure_quality(extraction_result)
            content_score = await self._assess_content_quality(extraction_result)
            consistency_score = await self._assess_data_consistency(extraction_result)
            completeness_score = await self._assess_completeness(extraction_result)
            
            # Calculate overall confidence
            overall_confidence = self._calculate_overall_confidence(
                structure_score,
                content_score, 
                consistency_score,
                completeness_score
            )
            
            # Create comprehensive confidence metrics
            confidence_metrics = ConfidenceMetrics(
                overall_confidence=overall_confidence,
                structure_confidence=structure_score,
                content_confidence=content_score,
                ocr_quality=self._estimate_ocr_quality(extraction_result)
            )
            
            logger.info(
                f"Quality assessment complete: {extraction_result.document_info.filename} "
                f"(Overall: {overall_confidence:.1f}%, Structure: {structure_score:.1f}%, "
                f"Content: {content_score:.1f}%)"
            )
            
            return confidence_metrics
            
        except Exception as e:
            logger.error(f"Quality assessment failed: {e}")
            # Return existing confidence metrics if assessment fails
            return extraction_result.confidence_metrics or ConfidenceMetrics(
                overall_confidence=50.0,
                structure_confidence=50.0,
                content_confidence=50.0,
                ocr_quality=None
            )
    
    async def _assess_structure_quality(self, result: ExtractionResult) -> float:
        """Assess the quality of table structure preservation."""
        
        if not result.table_data or not result.table_structure:
            return 0.0
        
        score = 100.0
        
        # Check column consistency
        if len(result.table_data) > 1:
            first_row_cols = len(result.table_data[0])
            inconsistent_rows = 0
            
            for row in result.table_data[1:]:
                if len(row) != first_row_cols:
                    inconsistent_rows += 1
            
            if inconsistent_rows > 0:
                consistency_penalty = (inconsistent_rows / len(result.table_data)) * 30
                score -= consistency_penalty
        
        # Check for reasonable table dimensions
        if result.table_structure.rows < 2:
            score -= 20  # Tables should have at least header + data
        
        if result.table_structure.columns < 2:
            score -= 15  # Tables should have at least 2 columns
        
        # Check for excessive merged cells (may indicate structure issues)
        if result.table_structure.merged_cells > (result.table_structure.rows * 0.3):
            score -= 25  # Too many merged cells suggests structure problems
        
        return max(0.0, min(100.0, score))
    
    async def _assess_content_quality(self, result: ExtractionResult) -> float:
        """Assess the quality of extracted content."""
        
        if not result.table_data:
            return 0.0
        
        score = 100.0
        total_cells = 0
        empty_cells = 0
        corrupted_cells = 0
        
        for row in result.table_data:
            for cell in row:
                total_cells += 1
                
                if not cell or not cell.strip():
                    empty_cells += 1
                elif self._is_corrupted_text(cell):
                    corrupted_cells += 1
        
        if total_cells == 0:
            return 0.0
        
        # Penalize excessive empty cells
        empty_ratio = empty_cells / total_cells
        if empty_ratio > 0.5:
            score -= (empty_ratio - 0.5) * 80  # Heavy penalty for mostly empty
        elif empty_ratio > 0.3:
            score -= (empty_ratio - 0.3) * 40  # Moderate penalty
        
        # Penalize corrupted text
        corruption_ratio = corrupted_cells / total_cells
        if corruption_ratio > 0.1:
            score -= corruption_ratio * 60
        
        return max(0.0, min(100.0, score))
    
    async def _assess_data_consistency(self, result: ExtractionResult) -> float:
        """Assess consistency of data types and patterns within columns."""
        
        if not result.table_data or len(result.table_data) < 2:
            return 80.0  # Neutral score for insufficient data
        
        score = 100.0
        num_columns = len(result.table_data[0])
        
        for col_idx in range(num_columns):
            column_data = []
            
            # Collect column data (skip header if present)
            start_row = 1 if result.table_structure and result.table_structure.has_header else 0
            
            for row_idx in range(start_row, len(result.table_data)):
                if col_idx < len(result.table_data[row_idx]):
                    cell_value = result.table_data[row_idx][col_idx].strip()
                    if cell_value:  # Only consider non-empty cells
                        column_data.append(cell_value)
            
            if len(column_data) > 1:
                consistency_score = self._calculate_column_consistency(column_data)
                # Weight by column importance (more data = more important)
                weight = min(1.0, len(column_data) / 10)
                score -= (100 - consistency_score) * weight * 0.1
        
        return max(0.0, min(100.0, score))
    
    async def _assess_completeness(self, result: ExtractionResult) -> float:
        """Assess completeness of extraction."""
        
        if not result.csv_content:
            return 0.0
        
        # Get CSV information
        csv_info = get_csv_info(result.csv_content)
        
        # Base score on data density
        data_density = csv_info.get('data_density', 0)
        
        # Penalty for very low data density
        if data_density < 50:
            return data_density * 0.8  # Scale down low-density extractions
        elif data_density < 70:
            return data_density * 0.9  # Moderate penalty
        else:
            return min(100.0, data_density)  # Good density
    
    def _calculate_overall_confidence(
        self,
        structure_score: float,
        content_score: float,
        consistency_score: float,
        completeness_score: float
    ) -> float:
        """Calculate weighted overall confidence score."""
        
        # Weighted average with structure and content being most important
        weights = {
            'structure': 0.3,
            'content': 0.35,
            'consistency': 0.2,
            'completeness': 0.15
        }
        
        overall = (
            structure_score * weights['structure'] +
            content_score * weights['content'] +
            consistency_score * weights['consistency'] +
            completeness_score * weights['completeness']
        )
        
        return round(overall, 1)
    
    def _estimate_ocr_quality(self, result: ExtractionResult) -> Optional[float]:
        """Estimate OCR quality for image-based documents."""
        
        # Only applicable for image-based documents
        if result.document_info.document_type.value not in ['png', 'pdf']:
            return None
        
        if not result.table_data:
            return 0.0
        
        # Analyze text quality indicators
        total_chars = 0
        suspicious_chars = 0
        
        for row in result.table_data:
            for cell in row:
                for char in cell:
                    total_chars += 1
                    
                    # Check for common OCR error patterns
                    if char in '|1lI0O':  # Commonly confused characters
                        # This is basic - real implementation would be more sophisticated
                        pass
                    elif ord(char) > 127:  # Non-ASCII characters
                        suspicious_chars += 1
        
        if total_chars == 0:
            return 0.0
        
        # Simple quality estimation
        quality = 100.0 - (suspicious_chars / total_chars * 100)
        return max(0.0, min(100.0, quality))
    
    def _is_corrupted_text(self, text: str) -> bool:
        """Check if text appears to be corrupted or garbled."""
        
        if len(text) < 2:
            return False
        
        # Check for excessive special characters
        special_char_ratio = sum(1 for c in text if not c.isalnum() and not c.isspace()) / len(text)
        if special_char_ratio > 0.5:
            return True
        
        # Check for repetitive patterns that suggest OCR errors
        if re.search(r'(.)\1{4,}', text):  # Same character repeated 5+ times
            return True
        
        # Check for excessive uppercase/lowercase mixing
        if len(text) > 5:
            case_changes = sum(1 for i in range(1, len(text)) 
                             if text[i-1].isalpha() and text[i].isalpha() 
                             and text[i-1].isupper() != text[i].isupper())
            if case_changes > len(text) * 0.3:
                return True
        
        return False
    
    def _calculate_column_consistency(self, column_data: List[str]) -> float:
        """Calculate consistency score for a column of data."""
        
        if len(column_data) < 2:
            return 100.0
        
        # Classify data types
        numeric_count = 0
        date_count = 0
        text_count = 0
        
        for value in column_data:
            if self._is_numeric(value):
                numeric_count += 1
            elif self._is_date_like(value):
                date_count += 1
            else:
                text_count += 1
        
        total = len(column_data)
        
        # Calculate consistency based on dominant type
        max_type_count = max(numeric_count, date_count, text_count)
        consistency = (max_type_count / total) * 100
        
        return consistency
    
    def _is_numeric(self, value: str) -> bool:
        """Check if value appears to be numeric."""
        
        # Remove common numeric formatting
        cleaned = re.sub(r'[,$%\s]', '', value)
        
        try:
            float(cleaned)
            return True
        except ValueError:
            return False
    
    def _is_date_like(self, value: str) -> bool:
        """Check if value appears to be a date."""
        
        # Basic date pattern matching
        date_patterns = [
            r'\d{1,2}[/-]\d{1,2}[/-]\d{2,4}',  # MM/DD/YYYY or DD/MM/YYYY
            r'\d{4}[/-]\d{1,2}[/-]\d{1,2}',     # YYYY/MM/DD
            r'\d{1,2}\s+\w+\s+\d{2,4}',         # DD Month YYYY
            r'\w+\s+\d{1,2},?\s+\d{2,4}'       # Month DD, YYYY
        ]
        
        for pattern in date_patterns:
            if re.search(pattern, value):
                return True
        
        return False
    
    def get_quality_recommendations(self, result: ExtractionResult) -> List[str]:
        """Get recommendations for improving extraction quality."""
        
        recommendations = []
        
        if not result.confidence_metrics:
            return ["Run quality assessment to get recommendations"]
        
        confidence = result.confidence_metrics
        
        # Overall quality recommendations
        if confidence.overall_confidence < 60:
            recommendations.append("Consider manual review - low overall confidence")
        
        # Structure-specific recommendations
        if confidence.structure_confidence < 70:
            recommendations.extend([
                "Check table structure alignment",
                "Verify column consistency",
                "Consider preprocessing document for better structure"
            ])
        
        # Content-specific recommendations
        if confidence.content_confidence < 70:
            recommendations.extend([
                "Review extracted text for accuracy",
                "Check for missing or corrupted data",
                "Consider higher quality source document"
            ])
        
        # OCR-specific recommendations
        if confidence.ocr_quality and confidence.ocr_quality < 70:
            recommendations.extend([
                "Improve source image quality",
                "Consider document enhancement before processing",
                "Manual verification recommended for critical data"
            ])
        
        return recommendations


# Global quality service instance
quality_service = QualityAssessmentService()


async def assess_quality(
    extraction_result: ExtractionResult,
    original_content: Optional[bytes] = None
) -> ConfidenceMetrics:
    """Assess extraction quality and return confidence metrics."""
    return await quality_service.assess_extraction_quality(extraction_result, original_content)


def get_quality_level(confidence_score: float) -> QualityLevel:
    """Get quality level based on confidence score."""
    settings = get_settings()
    
    if confidence_score >= settings.high_quality_threshold:
        return QualityLevel.HIGH
    elif confidence_score >= settings.review_confidence_threshold:
        return QualityLevel.MEDIUM
    elif confidence_score >= settings.min_confidence_threshold:
        return QualityLevel.LOW
    else:
        return QualityLevel.FAILED


def get_recommendations(result: ExtractionResult) -> List[str]:
    """Get quality improvement recommendations."""
    return quality_service.get_quality_recommendations(result)