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

class CustomOpenAI_Chat(OpenAI_Chat):
    """
    Custom OpenAI Chat implementation with LLM prompt caching support.
    """
    
    def submit_prompt(self, prompt, **kwargs) -> str:
        """
        Override submit_prompt to support OpenAI's prompt caching.
        
        This implementation follows OpenAI's prompt caching conventions:
        - Ensures consistent static system message for caching
        - Places dynamic content after static content
        - Uses prompt_cache_key for optimal cache routing
        - Monitors cache performance via cached_tokens
        """
        if prompt is None:
            raise Exception("Prompt is None")

        if len(prompt) == 0:
            raise Exception("Prompt is empty")
        
        # Check if LLM prompt caching is enabled
        enable_llm_cache = kwargs.get('enable_llm_cache', self.config.get('enable_llm_cache', False)) if self.config else False
        
        if not enable_llm_cache:
            # Use original submit_prompt without caching
            return super().submit_prompt(prompt, **kwargs)
        
        # Separate static system message from dynamic messages
        system_message = prompt[0]  # First message should be system message
        dynamic_messages = prompt[1:]  # Rest are dynamic (SQL examples + user question)
        
        if system_message.get("role") != "system":
            # Fall back to non-cached prompt if first message is not system
            return super().submit_prompt(prompt, **kwargs)
        
        # Count tokens for logging
        num_tokens = sum(len(msg["content"]) / 4 for msg in prompt)
        system_tokens = len(system_message["content"]) / 4
        dynamic_tokens = num_tokens - system_tokens
        
        print(f"🚀 OpenAI Prompt Caching: {system_tokens:.0f} system tokens (cached) + {dynamic_tokens:.0f} dynamic tokens = {num_tokens:.0f} total")
        
        # Determine model
        model = kwargs.get("model") or self.config.get("model") if self.config else None
        
        # Prepare API call parameters following OpenAI conventions
        api_params = {
            'messages': prompt,
            'stop': None,
            'temperature': self.temperature,
        }
        
        # Add model-specific parameters
        if model:
            api_params['model'] = model
        elif kwargs.get("engine"):
            api_params['engine'] = kwargs.get("engine")
        elif self.config and "engine" in self.config:
            api_params['engine'] = self.config["engine"]
        elif self.config and "model" in self.config:
            api_params['model'] = self.config["model"]
        else:
            # Default model selection
            if num_tokens > 3500:
                api_params['model'] = "gpt-3.5-turbo-16k"
            else:
                api_params['model'] = "gpt-3.5-turbo"
        
        # Check if model supports prompt caching (gpt-4o and newer)
        if self._supports_prompt_caching(api_params.get('model', '')):
            print(f"🎯 Model {api_params.get('model', 'default')} supports automatic prompt caching")
            
            # Add prompt_cache_key for optimal cache routing
            # This helps route requests to the same cache when they share common prefixes
            prompt_cache_key = self._generate_prompt_cache_key(system_message)
            if prompt_cache_key:
                api_params['extra_body'] = {'prompt_cache_key': prompt_cache_key}
                print(f"🔑 Using prompt_cache_key: {prompt_cache_key}")
            
            # Log caching eligibility based on OpenAI requirements
            if num_tokens >= 1024:
                print(f"💾 Prompt ({num_tokens:.0f} tokens) eligible for OpenAI caching (≥1024 tokens)")
                if system_tokens >= 256:
                    print(f"📋 Static system message ({system_tokens:.0f} tokens) will be cached")
            else:
                print(f"⚠️ Prompt ({num_tokens:.0f} tokens) too short for caching (requires ≥1024 tokens)")
        else:
            print(f"⚠️ Model {api_params.get('model', 'default')} does not support prompt caching (requires gpt-4o or newer)")
        
        # Make the API call - OpenAI handles caching automatically
        response = self.client.chat.completions.create(**api_params)
        
        # Log cache usage from response
        self._log_cache_usage(response)
        
        # Extract response
        for choice in response.choices:
            if "text" in choice:
                return choice.text
        
        return response.choices[0].message.content
    
    def _generate_prompt_cache_key(self, system_message: dict) -> str:
        """
        Generate a consistent prompt_cache_key for requests with the same static system message.
        
        This helps OpenAI route requests to the same cache, improving cache hit rates.
        """
        if not system_message or system_message.get("role") != "system":
            return None
        
        # Create a hash of the system message content for consistent routing
        import hashlib
        content = system_message.get("content", "")
        if not content:
            return None
        
        # Use a hash of the system message content as the cache key
        # This ensures requests with identical system messages get routed to the same cache
        cache_key = hashlib.md5(content.encode()).hexdigest()[:16]  # Use first 16 chars
        return f"vanna_system_{cache_key}"
    
    def _log_cache_usage(self, response):
        """
        Log cache usage information from the API response.
        """
        try:
            if hasattr(response, 'usage') and response.usage:
                # Check for cached_tokens in prompt_tokens_details
                if hasattr(response.usage, 'prompt_tokens_details'):
                    details = response.usage.prompt_tokens_details
                    if hasattr(details, 'cached_tokens'):
                        cached_tokens = details.cached_tokens
                        total_tokens = response.usage.prompt_tokens
                        
                        if cached_tokens > 0:
                            cache_hit_rate = (cached_tokens / total_tokens) * 100
                            print(f"✅ Cache hit: {cached_tokens}/{total_tokens} tokens cached ({cache_hit_rate:.1f}% hit rate)")
                        else:
                            print(f"🔄 Cache miss: 0/{total_tokens} tokens cached")
                # Fallback to direct cached_tokens if available
                elif hasattr(response.usage, 'cached_tokens'):
                    cached_tokens = response.usage.cached_tokens
                    total_tokens = response.usage.prompt_tokens
                    
                    if cached_tokens > 0:
                        cache_hit_rate = (cached_tokens / total_tokens) * 100
                        print(f"✅ Cache hit: {cached_tokens}/{total_tokens} tokens cached ({cache_hit_rate:.1f}% hit rate)")
                    else:
                        print(f"🔄 Cache miss: 0/{total_tokens} tokens cached")
        except Exception as e:
            print(f"⚠️ Could not parse cache usage information: {e}")
    
    def _supports_prompt_caching(self, model: str) -> bool:
        """
        Check if the model supports prompt caching.
        
        According to OpenAI docs: "Prompt Caching is enabled for all recent models, gpt-4o and newer."
        """
        # OpenAI models that support prompt caching (gpt-4o and newer)
        openai_cached_models = [
            'gpt-4o',
            'gpt-4o-mini', 
            'gpt-4o-2024-08-06',
            'gpt-4o-mini-2024-07-18',
            # Add newer models as they become available
        ]
        
        model_lower = model.lower()
        return any(cached_model in model_lower for cached_model in openai_cached_models)

class CustomVannaOpenAI(CustomVannaBase, ChromaDB_VectorStore, CustomOpenAI_Chat):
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
        CustomOpenAI_Chat.__init__(self, config=config)
        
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