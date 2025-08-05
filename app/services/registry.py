"""
AI Service Registry for managing multiple AI service providers.

This registry handles runtime service detection, graceful degradation,
and intelligent service selection with Gemini as the primary service.
"""

import asyncio
from typing import Dict, List, Optional, Type, Union

from app.core.config import get_settings
from app.core.logging import get_logger
from app.models.document import AIService, ServiceStatus, SystemHealth
from app.services.base import BaseAIService
from app.services.gemini_service import GeminiService, create_gemini_service

logger = get_logger(__name__)
settings = get_settings()


class AIServiceRegistry:
    """Registry for managing AI service instances and availability."""
    
    def __init__(self):
        self._services: Dict[AIService, BaseAIService] = {}
        self._service_status: Dict[AIService, ServiceStatus] = {}
        self._primary_service = AIService.GEMINI
        self._initialized = False
    
    async def initialize(self) -> None:
        """Initialize all available AI services."""
        if self._initialized:
            return
        
        logger.info("Initializing AI service registry...")
        
        # Initialize Gemini service (required)
        await self._initialize_gemini()
        
        # Initialize optional services
        await self._initialize_optional_services()
        
        # Update service status
        await self._update_service_status()
        
        self._initialized = True
        
        # Log final status
        self._log_initialization_status()
    
    async def get_primary_service(self) -> BaseAIService:
        """
        Get the primary AI service (Gemini).
        
        Raises:
            RuntimeError: If Gemini service is not available
        """
        if not self._initialized:
            await self.initialize()
        
        if AIService.GEMINI not in self._services:
            raise RuntimeError(
                "Gemini service is not available. The system cannot function without it."
            )
        
        return self._services[AIService.GEMINI]
    
    async def get_service(self, service_type: AIService) -> Optional[BaseAIService]:
        """Get a specific AI service by type."""
        if not self._initialized:
            await self.initialize()
        
        return self._services.get(service_type)
    
    async def get_available_services(self) -> List[BaseAIService]:
        """Get all available AI services."""
        if not self._initialized:
            await self.initialize()
        
        return list(self._services.values())
    
    async def get_best_service(
        self, 
        document_type: str = None,
        prefer_service: Optional[AIService] = None
    ) -> BaseAIService:
        """
        Get the best available service for a given task.
        
        Args:
            document_type: Type of document being processed
            prefer_service: Preferred service if available
            
        Returns:
            Best available AI service
        """
        if not self._initialized:
            await self.initialize()
        
        # If a specific service is preferred and available, use it
        if prefer_service and prefer_service in self._services:
            logger.info(f"Using preferred service: {prefer_service.value}")
            return self._services[prefer_service]
        
        # Service selection logic based on availability and document type
        if len(self._services) == 1:
            # Single service mode (Gemini only)
            logger.info("Running in single-service mode (Gemini only)")
            return await self.get_primary_service()
        
        # Multi-service mode: apply intelligent selection
        logger.info("Running in multi-service mode, selecting best service")
        
        # For now, prioritize Gemini as it's the most reliable
        # In future versions, this could include document-type specific logic
        return await self.get_primary_service()
    
    async def get_service_status(self) -> Dict[AIService, ServiceStatus]:
        """Get status of all configured services."""
        if not self._initialized:
            await self.initialize()
        
        return self._service_status.copy()
    
    async def get_system_health(self) -> SystemHealth:
        """Get overall system health status."""
        if not self._initialized:
            await self.initialize()
        
        services_status = list(self._service_status.values())
        available_services = [
            service.service.value 
            for service in services_status 
            if service.available
        ]
        
        return SystemHealth(
            services=services_status,
            single_api_mode=len(self._services) == 1,
            available_services=available_services,
            total_documents_processed=0,  # TODO: Implement metrics tracking
            successful_extractions=0,     # TODO: Implement metrics tracking
            average_processing_time=None  # TODO: Implement metrics tracking
        )
    
    async def refresh_service_status(self) -> None:
        """Refresh the status of all services."""
        await self._update_service_status()
    
    def is_single_api_mode(self) -> bool:
        """Check if running in single-API mode (Gemini only)."""
        return len(self._services) == 1 and AIService.GEMINI in self._services
    
    def has_service(self, service_type: AIService) -> bool:
        """Check if a specific service is available."""
        return service_type in self._services
    
    async def _initialize_gemini(self) -> None:
        """Initialize Gemini service (required)."""
        try:
            service = await create_gemini_service()
            if service:
                self._services[AIService.GEMINI] = service
                logger.info("✓ Gemini service initialized successfully")
            else:
                logger.error("✗ Failed to initialize Gemini service (REQUIRED)")
                # This is a critical error - system cannot function without Gemini
        except Exception as e:
            logger.error(f"✗ Critical error initializing Gemini service: {e}")
    
    async def _initialize_optional_services(self) -> None:
        """Initialize optional AI services (OpenAI, Claude)."""
        
        # Initialize OpenAI service if configured
        if settings.has_openai:
            try:
                # Import here to avoid dependency issues if OpenAI is not installed
                from app.services.openai_service import create_openai_service
                
                service = await create_openai_service()
                if service:
                    self._services[AIService.OPENAI] = service
                    logger.info("✓ OpenAI service initialized successfully")
                else:
                    logger.info("○ OpenAI service not available (optional)")
            except ImportError:
                logger.info("○ OpenAI dependencies not installed (optional)")
            except Exception as e:
                logger.warning(f"○ OpenAI service initialization failed: {e}")
        else:
            logger.info("○ OpenAI service not configured (optional)")
        
        # Initialize Claude service if configured
        if settings.has_anthropic:
            try:
                # Import here to avoid dependency issues if Anthropic is not installed
                from app.services.claude_service import create_claude_service
                
                service = await create_claude_service()
                if service:
                    self._services[AIService.ANTHROPIC] = service
                    logger.info("✓ Claude service initialized successfully")
                else:
                    logger.info("○ Claude service not available (optional)")
            except ImportError:
                logger.info("○ Claude dependencies not installed (optional)")
            except Exception as e:
                logger.warning(f"○ Claude service initialization failed: {e}")
        else:
            logger.info("○ Claude service not configured (optional)")
    
    async def _update_service_status(self) -> None:
        """Update the status of all services."""
        
        # Check Gemini status (required)
        gemini_available = AIService.GEMINI in self._services
        if gemini_available:
            try:
                gemini_available = await self._services[AIService.GEMINI].is_available()
            except Exception as e:
                logger.error(f"Gemini availability check failed: {e}")
                gemini_available = False
        
        self._service_status[AIService.GEMINI] = ServiceStatus(
            service=AIService.GEMINI,
            available=gemini_available,
            required=True,
            status="configured" if gemini_available else "unavailable",
            error_message=None if gemini_available else "Service unavailable"
        )
        
        # Check optional services
        for service_type in [AIService.OPENAI, AIService.ANTHROPIC]:
            if service_type in self._services:
                try:
                    available = await self._services[service_type].is_available()
                    status = "configured" if available else "unavailable"
                    error = None if available else "Service unavailable"
                except Exception as e:
                    available = False
                    status = "error"
                    error = str(e)
            else:
                available = False
                status = "not_configured"
                error = None
            
            self._service_status[service_type] = ServiceStatus(
                service=service_type,
                available=available,
                required=False,
                status=status,
                error_message=error
            )
    
    def _log_initialization_status(self) -> None:
        """Log the final initialization status."""
        
        logger.info("=== AI Service Registry Initialization Complete ===")
        
        for service_type, status in self._service_status.items():
            status_symbol = "✓" if status.available else ("✗" if status.required else "○")
            requirement = "REQUIRED" if status.required else "OPTIONAL"
            logger.info(f"{status_symbol} {service_type.value.upper()}: {status.status.upper()} ({requirement})")
        
        if self.is_single_api_mode():
            logger.info("📝 Running in SINGLE-API MODE (Gemini only)")
            logger.info("   • Full functionality available with Gemini")
            logger.info("   • Add OpenAI/Claude keys for enhanced features")
        else:
            service_count = len(self._services)
            logger.info(f"🚀 Running in MULTI-API MODE ({service_count} services)")
            logger.info("   • Enhanced accuracy and reliability available")
        
        logger.info("=" * 52)


# Global registry instance
_registry: Optional[AIServiceRegistry] = None


async def get_service_registry() -> AIServiceRegistry:
    """Get the global AI service registry instance."""
    global _registry
    
    if _registry is None:
        _registry = AIServiceRegistry()
        await _registry.initialize()
    
    return _registry


async def get_primary_service() -> BaseAIService:
    """Get the primary AI service (Gemini)."""
    registry = await get_service_registry()
    return await registry.get_primary_service()


async def get_best_service(
    document_type: str = None,
    prefer_service: Optional[AIService] = None
) -> BaseAIService:
    """Get the best available AI service for a task."""
    registry = await get_service_registry()
    return await registry.get_best_service(document_type, prefer_service)


async def refresh_services() -> None:
    """Refresh all service statuses."""
    registry = await get_service_registry()
    await registry.refresh_service_status()


async def validate_system_requirements() -> None:
    """Validate that system requirements are met."""
    registry = await get_service_registry()
    
    if not registry.has_service(AIService.GEMINI):
        raise RuntimeError(
            "GEMINI_API_KEY is required. The system cannot function without it. "
            "Please set your Gemini API key in the .env file or environment variables."
        )
    
    logger.info("✓ System requirements validated - Gemini service is available")