"""
CSV utilities for table data conversion and validation.
"""

import csv
import io
from typing import List, Tuple, Optional

from app.core.logging import get_logger

logger = get_logger(__name__)


class CSVProcessor:
    """Utility class for CSV processing and validation."""
    
    def __init__(self):
        self.default_dialect = csv.excel
        self.encoding = 'utf-8'
    
    def convert_table_to_csv(
        self, 
        table_data: List[List[str]], 
        has_header: bool = True,
        filename: str = "unknown"
    ) -> str:
        """
        Convert table data to CSV format.
        
        Args:
            table_data: 2D array of table data
            has_header: Whether first row is a header
            filename: Original filename for logging
            
        Returns:
            CSV formatted string
        """
        
        if not table_data or len(table_data) == 0:
            logger.warning(f"No table data to convert for {filename}")
            return ""
        
        try:
            # Validate and clean table data
            cleaned_data = self._clean_table_data(table_data)
            
            # Ensure consistent column count
            normalized_data = self._normalize_columns(cleaned_data)
            
            # Convert to CSV
            csv_content = self._write_csv_string(normalized_data)
            
            logger.info(
                f"CSV conversion complete for {filename}: "
                f"{len(normalized_data)} rows, {len(normalized_data[0]) if normalized_data else 0} columns"
            )
            
            return csv_content
            
        except Exception as e:
            logger.error(f"CSV conversion failed for {filename}: {e}")
            raise ValueError(f"Failed to convert table data to CSV: {e}")
    
    def validate_csv_structure(self, csv_content: str) -> Tuple[bool, List[str]]:
        """
        Validate CSV structure and format.
        
        Args:
            csv_content: CSV content string
            
        Returns:
            Tuple of (is_valid, list_of_issues)
        """
        
        issues = []
        
        if not csv_content or not csv_content.strip():
            issues.append("CSV content is empty")
            return False, issues
        
        try:
            # Parse CSV to check structure
            reader = csv.reader(io.StringIO(csv_content))
            rows = list(reader)
            
            if len(rows) == 0:
                issues.append("No rows found in CSV")
                return False, issues
            
            # Check column consistency
            if len(rows) > 1:
                first_row_cols = len(rows[0])
                for i, row in enumerate(rows[1:], start=1):
                    if len(row) != first_row_cols:
                        issues.append(f"Row {i} has {len(row)} columns, expected {first_row_cols}")
            
            # Check for completely empty rows
            empty_rows = [i for i, row in enumerate(rows) if not any(cell.strip() for cell in row)]
            if empty_rows:
                issues.append(f"Found {len(empty_rows)} completely empty rows")
            
            # Success if no critical issues
            is_valid = len(issues) == 0
            
            if is_valid:
                logger.info(f"CSV validation passed: {len(rows)} rows, {len(rows[0]) if rows else 0} columns")
            else:
                logger.warning(f"CSV validation issues found: {issues}")
            
            return is_valid, issues
            
        except Exception as e:
            issues.append(f"CSV parsing error: {str(e)}")
            return False, issues
    
    def get_csv_info(self, csv_content: str) -> dict:
        """
        Get information about CSV content.
        
        Args:
            csv_content: CSV content string
            
        Returns:
            Dictionary with CSV information
        """
        
        try:
            reader = csv.reader(io.StringIO(csv_content))
            rows = list(reader)
            
            if not rows:
                return {
                    "row_count": 0,
                    "column_count": 0,
                    "has_header": False,
                    "total_cells": 0,
                    "empty_cells": 0,
                    "data_density": 0.0
                }
            
            row_count = len(rows)
            column_count = len(rows[0]) if rows else 0
            total_cells = row_count * column_count
            
            # Count empty cells
            empty_cells = 0
            for row in rows:
                for cell in row:
                    if not cell.strip():
                        empty_cells += 1
            
            data_density = ((total_cells - empty_cells) / total_cells * 100) if total_cells > 0 else 0
            
            # Heuristic to detect header row
            has_header = self._detect_header_row(rows) if len(rows) > 1 else True
            
            return {
                "row_count": row_count,
                "column_count": column_count,
                "has_header": has_header,
                "total_cells": total_cells,
                "empty_cells": empty_cells,
                "data_density": round(data_density, 1)
            }
            
        except Exception as e:
            logger.error(f"Failed to get CSV info: {e}")
            return {
                "row_count": 0,
                "column_count": 0,
                "has_header": False,
                "total_cells": 0,
                "empty_cells": 0,
                "data_density": 0.0,
                "error": str(e)
            }
    
    def _clean_table_data(self, table_data: List[List[str]]) -> List[List[str]]:
        """Clean and normalize table data."""
        
        cleaned_data = []
        
        for row in table_data:
            cleaned_row = []
            for cell in row:
                if cell is None:
                    cleaned_row.append("")
                else:
                    # Convert to string and clean
                    cell_str = str(cell).strip()
                    # Remove problematic characters for CSV
                    cell_str = cell_str.replace('\r\n', ' ').replace('\r', ' ').replace('\n', ' ')
                    cleaned_row.append(cell_str)
            
            cleaned_data.append(cleaned_row)
        
        return cleaned_data
    
    def _normalize_columns(self, table_data: List[List[str]]) -> List[List[str]]:
        """Ensure all rows have the same number of columns."""
        
        if not table_data:
            return table_data
        
        # Find maximum column count
        max_columns = max(len(row) for row in table_data)
        
        # Pad rows with empty strings to match max columns
        normalized_data = []
        for row in table_data:
            while len(row) < max_columns:
                row.append("")
            normalized_data.append(row[:max_columns])  # Trim if somehow longer
        
        return normalized_data
    
    def _write_csv_string(self, table_data: List[List[str]]) -> str:
        """Write table data to CSV string."""
        
        output = io.StringIO()
        writer = csv.writer(
            output,
            dialect=self.default_dialect,
            quoting=csv.QUOTE_MINIMAL,
            lineterminator='\n'
        )
        
        for row in table_data:
            writer.writerow(row)
        
        return output.getvalue()
    
    def _detect_header_row(self, rows: List[List[str]]) -> bool:
        """Heuristic to detect if first row is a header."""
        
        if len(rows) < 2:
            return True  # Assume header if only one row
        
        first_row = rows[0]
        second_row = rows[1]
        
        # Check if first row has different characteristics than second row
        header_indicators = 0
        total_columns = len(first_row)
        
        for i in range(min(len(first_row), len(second_row))):
            first_cell = first_row[i].strip()
            second_cell = second_row[i].strip()
            
            if not first_cell or not second_cell:
                continue
            
            # Header indicators
            if first_cell.isalpha() and second_cell.isdigit():
                header_indicators += 1
            elif len(first_cell) > len(second_cell) and first_cell.isalpha():
                header_indicators += 1
            elif first_cell.endswith(':') or first_cell.isupper():
                header_indicators += 1
        
        # If more than half the columns show header indicators, assume header
        return header_indicators > (total_columns / 2)


# Global CSV processor instance
csv_processor = CSVProcessor()


def table_to_csv(
    table_data: List[List[str]], 
    has_header: bool = True, 
    filename: str = "unknown"
) -> str:
    """Convert table data to CSV format."""
    return csv_processor.convert_table_to_csv(table_data, has_header, filename)


def validate_csv(csv_content: str) -> Tuple[bool, List[str]]:
    """Validate CSV structure and format."""
    return csv_processor.validate_csv_structure(csv_content)


def get_csv_info(csv_content: str) -> dict:
    """Get information about CSV content."""
    return csv_processor.get_csv_info(csv_content)