# Document-to-CSV Extraction Service

A **Gemini-first** document processing system that extracts tabular data from PNG, PDF, DOCX, and XLSX files and converts them to standardized CSV format. Built with Google Gemini as the primary AI engine, with optional OpenAI and Claude integration for enhanced functionality.

## 🌟 Key Features

- **Multi-Format Support**: Process PNG, PDF, DOCX, and XLSX documents
- **Gemini-First Architecture**: Works perfectly with only Google Gemini API
- **Optional Multi-API Enhancement**: Add OpenAI/Claude for improved accuracy
- **Batch Processing**: Handle multiple documents with intelligent rate limiting
- **Quality Assessment**: Comprehensive confidence scoring and quality metrics
- **OHRBench Evaluation**: Adapted evaluation framework for accuracy measurement
- **RESTful API**: Complete FastAPI application with comprehensive endpoints
- **Production Ready**: Docker support, logging, monitoring, and error handling

## 🚀 Quick Start

### Prerequisites

- Python 3.11 or higher
- Google Gemini API key (REQUIRED)
- OpenAI API key (optional)
- Claude/Anthropic API key (optional)

### Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd document-csv-extractor
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment**:
   ```bash
   cp .env.example .env
   # Edit .env and add your API keys
   ```

4. **Set your Gemini API key** (REQUIRED):
   ```bash
   export GEMINI_API_KEY="your_gemini_api_key_here"
   ```

5. **Run the application**:
   ```bash
   python -m app.main
   ```

The API will be available at `http://localhost:8000` with documentation at `http://localhost:8000/docs`.

## 📋 Environment Configuration

Create a `.env` file with the following configuration:

```env
# REQUIRED - System won't work without this
GEMINI_API_KEY=your_gemini_api_key_here

# OPTIONAL - For enhanced multi-API functionality
OPENAI_API_KEY=your_openai_api_key_here
ANTHROPIC_API_KEY=your_anthropic_api_key_here

# Application Settings
HOST=0.0.0.0
PORT=8000
DEBUG=false
LOG_LEVEL=INFO

# Processing Configuration
MAX_FILE_SIZE_MB=10
BATCH_SIZE_LIMIT=50
PROCESSING_TIMEOUT_SECONDS=60

# Quality Thresholds
MIN_CONFIDENCE_THRESHOLD=40
REVIEW_CONFIDENCE_THRESHOLD=70
HIGH_QUALITY_THRESHOLD=80
```

## 🔧 API Usage

### Single Document Processing

```bash
curl -X POST "http://localhost:8000/api/v1/extract" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@your_document.pdf" \
  -F "preferred_service=gemini"
```

### Batch Processing

```bash
curl -X POST "http://localhost:8000/api/v1/extract/batch" \
  -H "Content-Type: multipart/form-data" \
  -F "files=@document1.pdf" \
  -F "files=@document2.xlsx" \
  -F "files=@document3.png"
```

### Health Check

```bash
curl http://localhost:8000/health
```

### Get Supported Formats

```bash
curl http://localhost:8000/api/v1/formats/supported
```

## 📊 Document Format Support

| Format | Processing Method | Typical Accuracy | Notes |
|--------|------------------|------------------|-------|
| **PNG** | Gemini Vision API + OCR | 80-85% | Best with high-quality scans |
| **PDF** | PDF→Image + Gemini Vision | 75-80% | First page extraction |
| **DOCX** | Native extraction + Gemini | 90-95% | Excellent for native documents |
| **XLSX** | Native data + Gemini validation | 95-98% | Highest accuracy format |

## 🏗️ Architecture Overview

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   FastAPI App   │────│  Document        │────│  AI Service     │
│   (REST API)    │    │  Processors      │    │  Registry       │
└─────────────────┘    └──────────────────┘    └─────────────────┘
                                │                        │
                       ┌────────┴────────┐              │
                       │                 │              │
               ┌───────▼────────┐ ┌──────▼──────┐      │
               │ Image Processor │ │Text Processor│      │
               │  (PNG, PDF)     │ │(DOCX, XLSX) │      │
               └────────────────┘ └─────────────┘      │
                                                        │
                              ┌─────────────────────────┼─────────────────┐
                              │                         │                 │
                    ┌─────────▼────────┐    ┌─────────▼────────┐ ┌───────▼────────┐
                    │ Gemini Service   │    │ OpenAI Service   │ │ Claude Service │
                    │   (REQUIRED)     │    │   (OPTIONAL)     │ │  (OPTIONAL)    │
                    └──────────────────┘    └──────────────────┘ └────────────────┘
```

### Core Components

1. **Document Processors**: Format-specific handlers for PNG, PDF, DOCX, XLSX
2. **AI Service Registry**: Runtime service detection and intelligent routing
3. **Gemini Service**: Primary AI engine with comprehensive error handling
4. **Quality Assessment**: Multi-dimensional confidence scoring
5. **Batch Processing**: Rate-limited concurrent document processing
6. **OHRBench Evaluation**: Accuracy measurement and quality metrics

## 🧪 Testing

Run the test suite:

```bash
# Run all tests
pytest

# Run only unit tests (fast)
pytest -m unit

# Run with coverage
pytest --cov=app --cov-report=html

# Run specific test file
pytest tests/test_gemini_integration.py
```

### Test Categories

- **Unit Tests**: Fast tests with no external dependencies
- **Integration Tests**: Tests requiring API keys (marked with `@pytest.mark.integration`)
- **API Tests**: FastAPI endpoint testing with mocked services

## 📈 Quality Metrics

The system provides comprehensive quality assessment:

### Confidence Scores

- **Overall Confidence**: Combined quality assessment (0-100%)
- **Structure Confidence**: Table layout preservation accuracy
- **Content Confidence**: Text extraction accuracy
- **OCR Quality**: Image-to-text conversion quality (for PNG/PDF)

### Quality Levels

- **High Quality** (≥80%): Ready for production use
- **Medium Quality** (60-79%): Spot-check recommended
- **Low Quality** (40-59%): Human review required
- **Failed** (<40%): Manual processing needed

### OHRBench Metrics

- **Edit Distance**: Character-level accuracy measurement
- **LCS Score**: Longest Common Subsequence matching
- **F1 Score**: Precision and recall balance
- **Exact Match**: Perfect table reproduction rate

## 🐳 Docker Deployment

```bash
# Build image
docker build -t document-csv-extractor .

# Run container
docker run -d -p 8000:8000 \
  -e GEMINI_API_KEY=your_key_here \
  --name doc-extractor \
  document-csv-extractor
```

## 📝 Development

### Project Structure

```
app/
├── api/                 # FastAPI routes and endpoints
├── core/               # Core configuration and logging
├── models/             # Pydantic data models
├── processors/         # Document format processors
├── services/           # AI services and business logic
├── utils/              # Utility functions
└── main.py            # Application entry point

tests/                  # Test suite
docs/                   # Additional documentation
samples/               # Sample documents for testing
```

### Adding New Document Formats

1. Create processor in `app/processors/`
2. Implement `BaseDocumentProcessor` interface
3. Add to `DocumentProcessorFactory`
4. Update supported formats in configuration

### Adding New AI Services

1. Create service in `app/services/`
2. Implement `BaseAIService` interface
3. Add to `AIServiceRegistry`
4. Update configuration and documentation

## 🚨 Single-API Mode (Gemini Only)

The system is designed to work perfectly with only Gemini API:

### ✅ What Works with Gemini Only

- **Full Functionality**: All document formats supported
- **Quality Assessment**: Comprehensive confidence scoring
- **Batch Processing**: Rate-limited concurrent processing
- **Error Recovery**: Robust retry logic and fallback mechanisms
- **API Endpoints**: Complete REST API functionality

### 🔧 Configuration for Single-API Mode

```env
# Only this is required
GEMINI_API_KEY=your_gemini_api_key_here

# These are optional and can be omitted
# OPENAI_API_KEY=
# ANTHROPIC_API_KEY=
```

### 📊 Expected Performance (Gemini Only)

| Document Quality | PNG/PDF | DOCX | XLSX |
|-----------------|---------|------|------|
| **Clean** | 80-85% | 90-95% | 95-98% |
| **Medium** | 70-75% | 85-90% | 90-95% |
| **Poor** | 55-60% | 75-80% | 80-85% |

## 🛠️ Troubleshooting

### Common Issues

**1. "GEMINI_API_KEY is required" Error**
```bash
# Solution: Set your Gemini API key
export GEMINI_API_KEY="your_key_here"
```

**2. Document Processing Fails**
- Check file format is supported (PNG, PDF, DOCX, XLSX)
- Verify file size is under limit (default 10MB)
- Ensure document is not corrupted or password-protected

**3. Low Confidence Scores**
- Try higher quality source documents
- Check for good table structure in original
- Consider preprocessing documents for better clarity

**4. Rate Limiting Issues**
- Default: 60 requests/minute for Gemini
- Adjust `GEMINI_REQUESTS_PER_MINUTE` in configuration
- Use batch processing for multiple documents

### Debug Mode

Enable debug logging:

```bash
export LOG_LEVEL=DEBUG
python -m app.main
```

### Health Checks

```bash
# Check system health
curl http://localhost:8000/health

# Check service status
curl http://localhost:8000/api/v1/services/status

# Refresh service status
curl -X POST http://localhost:8000/api/v1/services/refresh
```

## 📜 License

MIT License - see LICENSE file for details.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Development Setup

```bash
# Install development dependencies
pip install -r requirements.txt
pip install -e .

# Run tests
pytest

# Run linting
black app/ tests/
isort app/ tests/
mypy app/

# Start development server
uvicorn app.main:app --reload
```

## 📞 Support

- **Documentation**: Check `/docs` endpoint when running
- **Issues**: Create GitHub issues for bugs and feature requests
- **API Reference**: Available at `http://localhost:8000/docs`

---

**Built with ❤️ for efficient document processing using Google Gemini AI**