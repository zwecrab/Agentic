"""
Basic OHRBench evaluation service for assessing extraction quality.

This service implements core OHRBench metrics adapted for single-API (Gemini) evaluation:
- Edit Distance between extracted and ground truth data
- LCS (Longest Common Subsequence) metrics
- F1-Score for generation accuracy
- Exact Match rate
- Noise tolerance assessment
"""

import difflib
import re
from typing import Dict, List, Optional, Tuple

from app.core.logging import get_logger
from app.models.document import ExtractionResult

logger = get_logger(__name__)


class OHRBenchEvaluationService:
    """Basic OHRBench evaluation service adapted for Gemini-only processing."""
    
    def __init__(self):
        self.metrics_cache = {}
    
    async def evaluate_extraction(
        self,
        extraction_result: ExtractionResult,
        ground_truth: List[List[str]],
        evaluation_id: Optional[str] = None
    ) -> Dict:
        """
        Evaluate extraction result against ground truth using OHRBench metrics.
        
        Args:
            extraction_result: Extraction result to evaluate
            ground_truth: Ground truth table data
            evaluation_id: Optional identifier for caching
            
        Returns:
            Dictionary containing evaluation metrics
        """
        
        if not extraction_result.is_successful or not extraction_result.table_data:
            return self._create_failed_evaluation()
        
        try:
            extracted_data = extraction_result.table_data
            
            # Core OHRBench metrics
            edit_distance = self._calculate_edit_distance(extracted_data, ground_truth)
            lcs_metrics = self._calculate_lcs_metrics(extracted_data, ground_truth)
            f1_score = self._calculate_f1_score(extracted_data, ground_truth)
            exact_match = self._calculate_exact_match(extracted_data, ground_truth)
            
            # Additional quality metrics
            structural_accuracy = self._calculate_structural_accuracy(extracted_data, ground_truth)
            semantic_accuracy = self._calculate_semantic_accuracy(extracted_data, ground_truth)
            
            # Noise assessment
            noise_metrics = self._assess_noise_impact(extracted_data, ground_truth)
            
            evaluation_metrics = {
                'evaluation_id': evaluation_id,
                'document_name': extraction_result.document_info.filename,
                'core_metrics': {
                    'edit_distance': edit_distance,
                    'edit_distance_normalized': edit_distance / max(len(str(ground_truth)), 1),
                    'lcs_score': lcs_metrics['lcs_score'],
                    'lcs_precision': lcs_metrics['lcs_precision'],
                    'lcs_recall': lcs_metrics['lcs_recall'],
                    'f1_score': f1_score,
                    'exact_match': exact_match
                },
                'quality_metrics': {
                    'structural_accuracy': structural_accuracy,
                    'semantic_accuracy': semantic_accuracy,
                    'overall_quality': (structural_accuracy + semantic_accuracy) / 2
                },
                'noise_assessment': noise_metrics,
                'gemini_confidence': extraction_result.confidence_metrics.overall_confidence if extraction_result.confidence_metrics else 0.0,
                'processing_time': extraction_result.processing_metrics.processing_time_seconds if extraction_result.processing_metrics else 0.0
            }
            
            # Cache results if evaluation_id provided
            if evaluation_id:
                self.metrics_cache[evaluation_id] = evaluation_metrics
            
            logger.info(
                f"OHRBench evaluation completed: {extraction_result.document_info.filename} "
                f"(F1: {f1_score:.3f}, Exact Match: {exact_match:.3f})"
            )
            
            return evaluation_metrics
            
        except Exception as e:
            logger.error(f"OHRBench evaluation failed: {e}")
            return self._create_failed_evaluation(str(e))
    
    async def evaluate_batch(
        self,
        extraction_results: List[ExtractionResult],
        ground_truths: List[List[List[str]]],
        batch_id: Optional[str] = None
    ) -> Dict:
        """
        Evaluate a batch of extractions against ground truths.
        
        Args:
            extraction_results: List of extraction results
            ground_truths: List of ground truth data for each document
            batch_id: Optional batch identifier
            
        Returns:
            Aggregated evaluation metrics for the batch
        """
        
        if len(extraction_results) != len(ground_truths):
            raise ValueError("Number of extraction results must match number of ground truths")
        
        individual_evaluations = []
        
        # Evaluate each document
        for i, (result, truth) in enumerate(zip(extraction_results, ground_truths)):
            eval_id = f"{batch_id}_{i}" if batch_id else None
            evaluation = await self.evaluate_extraction(result, truth, eval_id)
            individual_evaluations.append(evaluation)
        
        # Aggregate metrics
        aggregated_metrics = self._aggregate_batch_metrics(individual_evaluations, batch_id)
        
        logger.info(
            f"Batch OHRBench evaluation completed: {len(extraction_results)} documents "
            f"(Avg F1: {aggregated_metrics['aggregated_metrics']['avg_f1_score']:.3f})"
        )
        
        return aggregated_metrics
    
    def _calculate_edit_distance(self, extracted: List[List[str]], ground_truth: List[List[str]]) -> int:
        """Calculate edit distance between extracted and ground truth data."""
        
        # Convert table data to flat strings for comparison
        extracted_str = self._table_to_string(extracted)
        ground_truth_str = self._table_to_string(ground_truth)
        
        # Calculate Levenshtein distance
        return self._levenshtein_distance(extracted_str, ground_truth_str)
    
    def _calculate_lcs_metrics(self, extracted: List[List[str]], ground_truth: List[List[str]]) -> Dict:
        """Calculate Longest Common Subsequence metrics."""
        
        extracted_cells = self._flatten_table(extracted)
        ground_truth_cells = self._flatten_table(ground_truth)
        
        # Find LCS
        lcs_length = self._lcs_length(extracted_cells, ground_truth_cells)
        
        # Calculate precision and recall
        precision = lcs_length / len(extracted_cells) if extracted_cells else 0.0
        recall = lcs_length / len(ground_truth_cells) if ground_truth_cells else 0.0
        
        # LCS score (F1-like metric)
        lcs_score = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        return {
            'lcs_length': lcs_length,
            'lcs_score': lcs_score,
            'lcs_precision': precision,
            'lcs_recall': recall
        }
    
    def _calculate_f1_score(self, extracted: List[List[str]], ground_truth: List[List[str]]) -> float:
        """Calculate F1 score for cell-level accuracy."""
        
        extracted_cells = set(self._flatten_table(extracted))
        ground_truth_cells = set(self._flatten_table(ground_truth))
        
        if not ground_truth_cells:
            return 1.0 if not extracted_cells else 0.0
        
        if not extracted_cells:
            return 0.0
        
        # Calculate precision and recall
        true_positives = len(extracted_cells.intersection(ground_truth_cells))
        precision = true_positives / len(extracted_cells)
        recall = true_positives / len(ground_truth_cells)
        
        # Calculate F1 score
        if precision + recall == 0:
            return 0.0
        
        return (2 * precision * recall) / (precision + recall)
    
    def _calculate_exact_match(self, extracted: List[List[str]], ground_truth: List[List[str]]) -> float:
        """Calculate exact match rate (table-level accuracy)."""
        
        # Normalize both tables for comparison
        extracted_normalized = self._normalize_table(extracted)
        ground_truth_normalized = self._normalize_table(ground_truth)
        
        return 1.0 if extracted_normalized == ground_truth_normalized else 0.0
    
    def _calculate_structural_accuracy(self, extracted: List[List[str]], ground_truth: List[List[str]]) -> float:
        """Calculate structural accuracy (table dimensions and layout)."""
        
        score = 100.0
        
        # Check row count accuracy
        if len(extracted) != len(ground_truth):
            row_diff = abs(len(extracted) - len(ground_truth))
            max_rows = max(len(extracted), len(ground_truth))
            score -= (row_diff / max_rows) * 40 if max_rows > 0 else 40
        
        # Check column count accuracy (for non-empty tables)
        if extracted and ground_truth:
            extracted_cols = len(extracted[0]) if extracted[0] else 0
            ground_truth_cols = len(ground_truth[0]) if ground_truth[0] else 0
            
            if extracted_cols != ground_truth_cols:
                col_diff = abs(extracted_cols - ground_truth_cols)
                max_cols = max(extracted_cols, ground_truth_cols)
                score -= (col_diff / max_cols) * 40 if max_cols > 0 else 40
        
        # Check cell alignment (for matching dimensions)
        if (len(extracted) == len(ground_truth) and 
            extracted and ground_truth and 
            len(extracted[0]) == len(ground_truth[0])):
            
            total_cells = len(extracted) * len(extracted[0])
            misaligned_cells = 0
            
            for i in range(len(extracted)):
                for j in range(len(extracted[i])):
                    if (j >= len(ground_truth[i]) or 
                        extracted[i][j].strip() != ground_truth[i][j].strip()):
                        if extracted[i][j].strip() and ground_truth[i][j].strip():  # Both non-empty
                            misaligned_cells += 1
            
            if total_cells > 0:
                alignment_accuracy = (total_cells - misaligned_cells) / total_cells
                score = score * alignment_accuracy
        
        return max(0.0, min(100.0, score)) / 100.0
    
    def _calculate_semantic_accuracy(self, extracted: List[List[str]], ground_truth: List[List[str]]) -> float:
        """Calculate semantic accuracy (content meaning preservation)."""
        
        if not extracted or not ground_truth:
            return 0.0
        
        # Compare content similarity using fuzzy matching
        total_comparisons = 0
        semantic_matches = 0
        
        # Compare cells where both tables have content
        max_rows = min(len(extracted), len(ground_truth))
        
        for i in range(max_rows):
            if i < len(extracted) and i < len(ground_truth):
                max_cols = min(len(extracted[i]), len(ground_truth[i]))
                
                for j in range(max_cols):
                    if j < len(extracted[i]) and j < len(ground_truth[i]):
                        extracted_cell = extracted[i][j].strip()
                        ground_truth_cell = ground_truth[i][j].strip()
                        
                        if extracted_cell or ground_truth_cell:  # At least one is non-empty
                            total_comparisons += 1
                            
                            # Fuzzy string matching
                            similarity = difflib.SequenceMatcher(
                                None, 
                                extracted_cell.lower(), 
                                ground_truth_cell.lower()
                            ).ratio()
                            
                            if similarity >= 0.8:  # 80% similarity threshold
                                semantic_matches += 1
                            elif similarity >= 0.6:  # Partial credit for moderate similarity
                                semantic_matches += 0.5
        
        return semantic_matches / total_comparisons if total_comparisons > 0 else 0.0
    
    def _assess_noise_impact(self, extracted: List[List[str]], ground_truth: List[List[str]]) -> Dict:
        """Assess impact of different types of noise on extraction."""
        
        # Analyze extraction errors to categorize noise types
        semantic_errors = 0
        formatting_errors = 0
        structural_errors = 0
        
        total_errors = 0
        
        # Compare cell by cell to identify error types
        max_rows = min(len(extracted), len(ground_truth))
        
        for i in range(max_rows):
            if i < len(extracted) and i < len(ground_truth):
                max_cols = min(len(extracted[i]), len(ground_truth[i]))
                
                for j in range(max_cols):
                    if j < len(extracted[i]) and j < len(ground_truth[i]):
                        extracted_cell = extracted[i][j].strip()
                        ground_truth_cell = ground_truth[i][j].strip()
                        
                        if extracted_cell != ground_truth_cell:
                            total_errors += 1
                            
                            # Categorize error type
                            if self._is_semantic_error(extracted_cell, ground_truth_cell):
                                semantic_errors += 1
                            elif self._is_formatting_error(extracted_cell, ground_truth_cell):
                                formatting_errors += 1
                            else:
                                structural_errors += 1
        
        # Calculate noise impact percentages
        noise_metrics = {
            'total_errors': total_errors,
            'semantic_noise_rate': semantic_errors / total_errors if total_errors > 0 else 0.0,
            'formatting_noise_rate': formatting_errors / total_errors if total_errors > 0 else 0.0,
            'structural_noise_rate': structural_errors / total_errors if total_errors > 0 else 0.0,
            'noise_tolerance_score': 1.0 - (total_errors / (max_rows * 10)) if max_rows > 0 else 1.0  # Assuming avg 10 cells per row
        }
        
        return noise_metrics
    
    def _aggregate_batch_metrics(self, individual_evaluations: List[Dict], batch_id: Optional[str]) -> Dict:
        """Aggregate individual evaluation metrics into batch summary."""
        
        if not individual_evaluations:
            return {'batch_id': batch_id, 'individual_evaluations': [], 'aggregated_metrics': {}}
        
        # Extract core metrics
        edit_distances = [e['core_metrics']['edit_distance_normalized'] for e in individual_evaluations]
        f1_scores = [e['core_metrics']['f1_score'] for e in individual_evaluations]
        exact_matches = [e['core_metrics']['exact_match'] for e in individual_evaluations]
        lcs_scores = [e['core_metrics']['lcs_score'] for e in individual_evaluations]
        
        # Calculate aggregated metrics
        aggregated_metrics = {
            'total_documents': len(individual_evaluations),
            'avg_edit_distance': sum(edit_distances) / len(edit_distances),
            'avg_f1_score': sum(f1_scores) / len(f1_scores),
            'avg_lcs_score': sum(lcs_scores) / len(lcs_scores),
            'exact_match_rate': sum(exact_matches) / len(exact_matches),
            'perfect_extractions': sum(exact_matches),
            'avg_structural_accuracy': sum(e['quality_metrics']['structural_accuracy'] for e in individual_evaluations) / len(individual_evaluations),
            'avg_semantic_accuracy': sum(e['quality_metrics']['semantic_accuracy'] for e in individual_evaluations) / len(individual_evaluations),
        }
        
        return {
            'batch_id': batch_id,
            'individual_evaluations': individual_evaluations,
            'aggregated_metrics': aggregated_metrics
        }
    
    # Helper methods
    
    def _table_to_string(self, table: List[List[str]]) -> str:
        """Convert table to string representation."""
        return '\n'.join(['\t'.join(row) for row in table])
    
    def _flatten_table(self, table: List[List[str]]) -> List[str]:
        """Flatten table to list of cell values."""
        return [cell.strip() for row in table for cell in row if cell.strip()]
    
    def _normalize_table(self, table: List[List[str]]) -> List[List[str]]:
        """Normalize table for comparison."""
        return [[cell.strip().lower() for cell in row] for row in table]
    
    def _levenshtein_distance(self, s1: str, s2: str) -> int:
        """Calculate Levenshtein distance between two strings."""
        if len(s1) < len(s2):
            return self._levenshtein_distance(s2, s1)
        
        if len(s2) == 0:
            return len(s1)
        
        previous_row = list(range(len(s2) + 1))
        for i, c1 in enumerate(s1):
            current_row = [i + 1]
            for j, c2 in enumerate(s2):
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (c1 != c2)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row
        
        return previous_row[-1]
    
    def _lcs_length(self, seq1: List[str], seq2: List[str]) -> int:
        """Calculate longest common subsequence length."""
        m, n = len(seq1), len(seq2)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if seq1[i-1] == seq2[j-1]:
                    dp[i][j] = dp[i-1][j-1] + 1
                else:
                    dp[i][j] = max(dp[i-1][j], dp[i][j-1])
        
        return dp[m][n]
    
    def _is_semantic_error(self, extracted: str, ground_truth: str) -> bool:
        """Check if error is semantic (meaning-related)."""
        # Simple heuristic: if words are similar but different
        extracted_words = set(re.findall(r'\w+', extracted.lower()))
        ground_truth_words = set(re.findall(r'\w+', ground_truth.lower()))
        
        if not extracted_words or not ground_truth_words:
            return False
        
        overlap = len(extracted_words.intersection(ground_truth_words))
        total_unique = len(extracted_words.union(ground_truth_words))
        
        # High word overlap suggests semantic similarity with minor differences
        return (overlap / total_unique) > 0.5 if total_unique > 0 else False
    
    def _is_formatting_error(self, extracted: str, ground_truth: str) -> bool:
        """Check if error is formatting-related (whitespace, punctuation)."""
        # Remove all formatting and compare
        extracted_clean = re.sub(r'[^\w]', '', extracted.lower())
        ground_truth_clean = re.sub(r'[^\w]', '', ground_truth.lower())
        
        return extracted_clean == ground_truth_clean
    
    def _create_failed_evaluation(self, error_message: str = "Evaluation failed") -> Dict:
        """Create evaluation result for failed extractions."""
        return {
            'evaluation_id': None,
            'document_name': 'unknown',
            'core_metrics': {
                'edit_distance': float('inf'),
                'edit_distance_normalized': 1.0,
                'lcs_score': 0.0,
                'lcs_precision': 0.0,
                'lcs_recall': 0.0,
                'f1_score': 0.0,
                'exact_match': 0.0
            },
            'quality_metrics': {
                'structural_accuracy': 0.0,
                'semantic_accuracy': 0.0,
                'overall_quality': 0.0
            },
            'noise_assessment': {
                'total_errors': 0,
                'semantic_noise_rate': 0.0,
                'formatting_noise_rate': 0.0,
                'structural_noise_rate': 0.0,
                'noise_tolerance_score': 0.0
            },
            'gemini_confidence': 0.0,
            'processing_time': 0.0,
            'error': error_message
        }


# Global evaluation service instance
evaluation_service = OHRBenchEvaluationService()


async def evaluate_against_ground_truth(
    extraction_result: ExtractionResult,
    ground_truth: List[List[str]],
    evaluation_id: Optional[str] = None
) -> Dict:
    """Evaluate extraction result against ground truth."""
    return await evaluation_service.evaluate_extraction(extraction_result, ground_truth, evaluation_id)


async def evaluate_batch_against_ground_truth(
    extraction_results: List[ExtractionResult],
    ground_truths: List[List[List[str]]],
    batch_id: Optional[str] = None
) -> Dict:
    """Evaluate batch of extractions against ground truths."""
    return await evaluation_service.evaluate_batch(extraction_results, ground_truths, batch_id)