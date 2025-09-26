"""
Custom Vanna implementations for Aera-AI project.
These extend the original Vanna components with custom functionality.
"""

import os
import logging
from typing import Dict, List, Any, Optional

# Import the original Vanna components
from .openai import OpenAI_Chat
from .anthropic import Anthropic_Chat
from .chromadb import ChromaDB_VectorStore
from .base.custom_base import CustomVannaBase

logger = logging.getLogger(__name__)

class CustomVannaOpenAI(CustomVannaBase, ChromaDB_VectorStore, OpenAI_Chat):
    """
    Custom Vanna implementation combining OpenAI chat with ChromaDB vector store.
    Extends the original MyVannaOpenAI with enhanced Aera-AI functionality.
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        """Initialize custom Vanna OpenAI implementation."""
        # Disable ChromaDB telemetry to fix capture() errors
        os.environ['ANONYMIZED_TELEMETRY'] = 'False'
        
        # Initialize parent classes
        CustomVannaBase.__init__(self, config=config)
        ChromaDB_VectorStore.__init__(self, config=config)
        OpenAI_Chat.__init__(self, config=config)
        
        self.logger = logging.getLogger(self.__class__.__name__)
        self.debug_config = config.get('debug_config', {}) if config else {}
        
        logger.info("Initialized CustomVannaOpenAI with Aera-AI enhancements")

class CustomVannaAnthropic(CustomVannaBase, ChromaDB_VectorStore, Anthropic_Chat):
    """
    Custom Vanna implementation combining Anthropic chat with ChromaDB vector store.
    Extends the original MyVannaAnthropic with enhanced Aera-AI functionality.
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        """Initialize custom Vanna Anthropic implementation."""
        # Disable ChromaDB telemetry to fix capture() errors
        os.environ['ANONYMIZED_TELEMETRY'] = 'False'
        
        # Initialize parent classes
        CustomVannaBase.__init__(self, config=config)
        ChromaDB_VectorStore.__init__(self, config=config)
        Anthropic_Chat.__init__(self, config=config)
        
        self.logger = logging.getLogger(self.__class__.__name__)
        self.debug_config = config.get('debug_config', {}) if config else {}
        
        logger.info("Initialized CustomVannaAnthropic with Aera-AI enhancements")

# Export the custom implementations
__all__ = ['CustomVannaOpenAI', 'CustomVannaAnthropic']
