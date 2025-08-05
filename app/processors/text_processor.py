"""
Text document processor for DOCX and XLSX files.

Handles native text extraction and preprocessing for Gemini text API.
"""

import re
from typing import List, Union

from docx import Document
from openpyxl import load_workbook

from app.core.config import get_settings
from app.models.document import DocumentType
from app.processors.base import BaseDocumentProcessor, CorruptedDocumentError

settings = get_settings()


class TextDocumentProcessor(BaseDocumentProcessor):
    """Base processor for text-based document formats."""
    
    def __init__(self, document_type: DocumentType):
        super().__init__(document_type)
        
        # Text processing settings
        self.max_text_length = 50000  # Max text length for AI processing
        
    async def preprocess_for_ai(self, content: str, filename: str) -> str:
        """Preprocess text content for optimal AI processing."""
        
        self._log_processing_step("Preprocessing text for AI", filename)
        
        try:
            # Clean and normalize text
            processed_content = await self._clean_text(content)
            processed_content = await self._structure_text(processed_content)
            processed_content = await self._truncate_if_needed(processed_content)
            
            self._log_processing_step(
                "Text preprocessing complete", 
                filename,
                f"({len(content)} -> {len(processed_content)} chars)"
            )
            
            return processed_content
            
        except Exception as e:
            self.logger.warning(f"Text preprocessing failed for {filename}: {e}")
            # Return original content if preprocessing fails
            return content[:self.max_text_length]
    
    async def _clean_text(self, text: str) -> str:
        """Clean and normalize text content."""
        
        if not text:
            return ""
        
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove control characters except newlines and tabs
        text = re.sub(r'[\x00-\x08\x0B-\x0C\x0E-\x1F\x7F]', '', text)
        
        # Normalize line endings
        text = re.sub(r'\r\n|\r', '\n', text)
        
        # Remove excessive newlines (keep max 2 consecutive)
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        return text.strip()
    
    async def _structure_text(self, text: str) -> str:
        """Add structure markers to help AI identify tables."""
        
        # This is a basic implementation that can be enhanced
        # Look for patterns that suggest tabular data
        
        lines = text.split('\n')
        structured_lines = []
        
        for line in lines:
            line = line.strip()
            if not line:
                structured_lines.append(line)
                continue
            
            # Detect potential table rows (multiple tabs or aligned spaces)
            if '\t' in line and line.count('\t') >= 2:
                structured_lines.append(f"[TABLE_ROW] {line}")
            elif self._looks_like_table_row(line):
                structured_lines.append(f"[TABLE_ROW] {line}")
            else:
                structured_lines.append(line)
        
        return '\n'.join(structured_lines)
    
    def _looks_like_table_row(self, line: str) -> bool:
        """Heuristic to detect if a line looks like a table row."""
        
        # Check for multiple aligned spaces (common in formatted tables)
        if re.search(r'\s{3,}', line):
            # Count potential columns (separated by 3+ spaces)
            columns = re.split(r'\s{3,}', line.strip())
            if len(columns) >= 2:
                return True
        
        # Check for pipe-separated values
        if '|' in line and line.count('|') >= 2:
            return True
        
        # Check for comma-separated values (basic CSV detection)
        if ',' in line and line.count(',') >= 2:
            # Make sure it's not just a sentence with commas
            parts = line.split(',')
            if len(parts) >= 3 and all(len(part.strip()) < 50 for part in parts):
                return True
        
        return False
    
    async def _truncate_if_needed(self, text: str) -> str:
        """Truncate text if it exceeds maximum length."""
        
        if len(text) <= self.max_text_length:
            return text
        
        self.logger.warning(
            f"Text content truncated from {len(text)} to {self.max_text_length} characters"
        )
        
        # Try to truncate at a natural break point
        truncated = text[:self.max_text_length]
        
        # Find last complete line
        last_newline = truncated.rfind('\n')
        if last_newline > self.max_text_length * 0.8:  # If we're not losing too much
            truncated = truncated[:last_newline]
        
        return truncated


class DOCXProcessor(TextDocumentProcessor):
    """Processor specifically for DOCX files."""
    
    def __init__(self):
        super().__init__(DocumentType.DOCX)
    
    async def extract_content(self, file_data: bytes, filename: str) -> str:
        """Extract text content from DOCX file."""
        
        self._log_processing_step("Extracting DOCX content", filename)
        
        try:
            import io
            
            # Load document
            doc = Document(io.BytesIO(file_data))
            
            # Extract text from paragraphs
            text_content = []
            
            # Process tables first (they're often the target content)
            for table in doc.tables:
                table_text = self._extract_table_text(table)
                if table_text:
                    text_content.append("[TABLE_START]")
                    text_content.append(table_text)
                    text_content.append("[TABLE_END]")
            
            # Process paragraphs
            for paragraph in doc.paragraphs:
                text = paragraph.text.strip()
                if text:
                    text_content.append(text)
            
            extracted_text = '\n'.join(text_content)
            
            self._log_processing_step(
                "DOCX content extracted", 
                filename,
                f"({len(extracted_text)} chars)"
            )
            
            return extracted_text
            
        except Exception as e:
            raise self._handle_processing_error(e, filename)
    
    def validate_document(self, file_data: bytes, filename: str) -> bool:
        """Validate DOCX document."""
        
        try:
            import io
            
            doc = Document(io.BytesIO(file_data))
            
            # Check if document has content
            has_content = (
                len(doc.paragraphs) > 0 or 
                len(doc.tables) > 0
            )
            
            return has_content
            
        except Exception as e:
            self.logger.warning(f"DOCX validation failed for {filename}: {e}")
            return False
    
    def get_processing_hints(self, filename: str) -> dict:
        """Get processing hints for AI service."""
        
        return {
            "content_type": "text",
            "document_type": "docx",
            "expected_elements": ["tables", "structured_text", "formatted_content"],
            "processing_notes": [
                "Native DOCX table extraction available",
                "May contain complex formatting",
                "Look for embedded tables and structured data"
            ]
        }
    
    def _extract_table_text(self, table) -> str:
        """Extract text from a DOCX table."""
        
        table_rows = []
        
        for row in table.rows:
            cell_texts = []
            for cell in row.cells:
                cell_text = cell.text.strip()
                cell_texts.append(cell_text)
            
            if any(cell_texts):  # Only add non-empty rows
                table_rows.append('\t'.join(cell_texts))
        
        return '\n'.join(table_rows) if table_rows else ""


class XLSXProcessor(TextDocumentProcessor):
    """Processor specifically for XLSX files."""
    
    def __init__(self):
        super().__init__(DocumentType.XLSX)
    
    async def extract_content(self, file_data: bytes, filename: str) -> str:
        """Extract content from XLSX file."""
        
        self._log_processing_step("Extracting XLSX content", filename)
        
        try:
            import io
            
            # Load workbook
            workbook = load_workbook(io.BytesIO(file_data), data_only=True)
            
            # Extract content from all worksheets
            all_content = []
            
            for sheet_name in workbook.sheetnames:
                worksheet = workbook[sheet_name]
                
                sheet_content = await self._extract_worksheet_content(worksheet, sheet_name)
                if sheet_content:
                    all_content.append(f"[WORKSHEET: {sheet_name}]")
                    all_content.append(sheet_content)
                    all_content.append(f"[END_WORKSHEET: {sheet_name}]")
            
            extracted_text = '\n\n'.join(all_content)
            
            self._log_processing_step(
                "XLSX content extracted", 
                filename,
                f"({len(extracted_text)} chars, {len(workbook.sheetnames)} sheets)"
            )
            
            return extracted_text
            
        except Exception as e:
            raise self._handle_processing_error(e, filename)
    
    def validate_document(self, file_data: bytes, filename: str) -> bool:
        """Validate XLSX document."""
        
        try:
            import io
            
            workbook = load_workbook(io.BytesIO(file_data), data_only=True)
            
            # Check if workbook has sheets with content
            has_content = False
            for sheet_name in workbook.sheetnames:
                worksheet = workbook[sheet_name]
                if worksheet.max_row > 0 and worksheet.max_column > 0:
                    has_content = True
                    break
            
            return has_content
            
        except Exception as e:
            self.logger.warning(f"XLSX validation failed for {filename}: {e}")
            return False
    
    def get_processing_hints(self, filename: str) -> dict:
        """Get processing hints for AI service."""
        
        return {
            "content_type": "spreadsheet",
            "document_type": "xlsx",
            "expected_elements": ["tables", "data_grids", "calculations", "structured_data"],
            "processing_notes": [
                "Native Excel data extraction",
                "May contain multiple worksheets",
                "Formulas resolved to values",
                "Preserve cell relationships and structure"
            ]
        }
    
    async def _extract_worksheet_content(self, worksheet, sheet_name: str) -> str:
        """Extract content from a single worksheet."""
        
        if worksheet.max_row == 0 or worksheet.max_column == 0:
            return ""
        
        # Get all data from the worksheet
        rows = []
        
        for row in worksheet.iter_rows(
            min_row=1, 
            max_row=worksheet.max_row,
            min_col=1, 
            max_col=worksheet.max_column,
            values_only=True
        ):
            # Convert row values to strings, handling None values
            row_values = []
            for cell_value in row:
                if cell_value is None:
                    row_values.append("")
                else:
                    row_values.append(str(cell_value))
            
            # Only add rows that have at least one non-empty cell
            if any(cell.strip() for cell in row_values):
                rows.append('\t'.join(row_values))
        
        return '\n'.join(rows)