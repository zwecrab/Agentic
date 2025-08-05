#!/usr/bin/env python3
"""
Production startup script for Document-to-CSV Extraction Service.
Ensures proper environment configuration and virtual environment compatibility.
"""

import os
import sys
from pathlib import Path

def main():
    """Start the server with proper environment configuration."""
    
    # Set project root
    project_root = Path(__file__).parent
    sys.path.insert(0, str(project_root))
    
    # Explicitly set environment variables for reliability
    os.environ['GEMINI_API_KEY'] = 'AIzaSyDwqYiEAKqQr0UYqb4wQEqOOPmxEU7ytuc'
    
    # Clear optional API keys for single-API mode
    os.environ.pop('OPENAI_API_KEY', None)
    os.environ.pop('CLAUDE_API_KEY', None)
    
    try:
        print("Document-to-CSV Extraction Service")
        print("=" * 50)
        print(f"Working Directory: {project_root}")
        print(f"Python Executable: {sys.executable}")
        print(f"Virtual Environment: {sys.prefix}")
        
        # Import and test configuration
        from app.core.config import settings, get_service_status
        from app.core.logging import setup_logging
        
        # Setup logging
        setup_logging()
        
        # Print service status
        status = get_service_status()
        print(f"\nService Configuration:")
        for service, info in status.items():
            status_symbol = "[OK]" if info["available"] else ("[ERROR]" if info["required"] else "[SKIP]")
            print(f"  {status_symbol} {service.upper()}: {info['status'].upper()}")
        
        print(f"\nApplication Mode: {'SINGLE-API (Gemini only)' if settings.is_single_api_mode else 'MULTI-API'}")
        
        # Import the application
        import uvicorn
        from app.main import app
        
        # Server configuration
        host = "localhost"
        port = 8000
        
        print(f"\nStarting server...")
        print(f"  URL: http://{host}:{port}")
        print(f"  API Documentation: http://{host}:{port}/docs")
        print(f"  Health Check: http://{host}:{port}/health")
        print(f"\nPress Ctrl+C to stop the server")
        print("-" * 50)
        
        # Start the server
        uvicorn.run(
            app,
            host=host,
            port=port,
            log_level="info",
            reload=False,
            access_log=True
        )
        
    except KeyboardInterrupt:
        print("\n[STOP] Server stopped by user")
        return 0
    except ImportError as e:
        print(f"\n[ERROR] Missing dependency: {e}")
        print("Make sure you have installed requirements:")
        print("pip install -r requirements.txt")
        return 1
    except Exception as e:
        print(f"\n[ERROR] Failed to start server: {e}")
        print("Check the error message above for details.")
        return 1

if __name__ == "__main__":
    sys.exit(main())