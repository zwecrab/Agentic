#!/usr/bin/env python3
"""
Convenient script to run the Document-to-CSV Extraction Service.

This script provides a simple way to start the application with proper
configuration validation and service status reporting.
"""

import os
import sys
from pathlib import Path

# Add app to Python path
sys.path.insert(0, str(Path(__file__).parent))

if __name__ == "__main__":
    import uvicorn
    from app.core.config import get_settings, validate_required_services, print_service_status
    from app.core.logging import setup_logging
    
    # Setup logging
    setup_logging()
    
    # Get settings
    settings = get_settings()
    
    try:
        # Validate configuration
        validate_required_services()
        
        # Print service configuration status
        print_service_status()
        
        print(f"\n[START] Starting Document-to-CSV Extraction Service...")
        print(f"[INFO] Server will be available at: http://{settings.host}:{settings.port}")
        print(f"[INFO] API Documentation: http://{settings.host}:{settings.port}/docs")
        print(f"[INFO] Health Check: http://{settings.host}:{settings.port}/health")
        print(f"\n[TIP] Set GEMINI_API_KEY environment variable if not already configured")
        print(f"[INFO] Press Ctrl+C to stop the server\n")
        
        # Run the application
        uvicorn.run(
            "app.main:app",
            host=settings.host,
            port=settings.port,
            reload=settings.debug,
            log_level=settings.log_level.lower(),
            access_log=True
        )
        
    except KeyboardInterrupt:
        print("\n[STOP] Server stopped by user")
        sys.exit(0)
    except Exception as e:
        print(f"\n[ERROR] Failed to start server: {e}")
        sys.exit(1)