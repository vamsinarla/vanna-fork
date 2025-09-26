"""
Custom VannaBase implementation for Aera-AI project.
This extends the original VannaBase with custom functionality.
"""

import logging
from typing import Dict, List, Any, Optional
from .base import VannaBase

logger = logging.getLogger(__name__)

class CustomVannaBase(VannaBase):
    """
    Custom VannaBase implementation with Aera-AI specific enhancements.
    
    This class extends the original VannaBase to provide:
    - Enhanced logging and debugging capabilities
    - Custom SQL validation logic
    - Improved error handling
    - Aera-specific business logic integration
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        """Initialize custom VannaBase with enhanced configuration."""
        super().__init__(config)
        self.logger = logging.getLogger(self.__class__.__name__)
        self.debug_config = config.get('debug_config', {}) if config else {}
        self.aera_config = config.get('aera_config', {}) if config else {}
        
        
        # Initialize custom features
        self._setup_custom_features()
    
    def _setup_custom_features(self):
        """Setup custom features specific to Aera-AI."""
        self.logger.info("Initializing Aera-AI custom VannaBase features")
        
        # Add any custom initialization logic here
        # For example:
        # - Custom SQL validation rules
        # - Enhanced logging configuration
        # - Business-specific metadata handling
    
    def log(self, message: str, title: str = "Info"):
        """Enhanced logging with Aera-AI specific formatting."""
        if title.lower() in ['error', 'err']:
            self.logger.error(f"[Aera-AI] {title}: {message}")
        elif title.lower() in ['warning', 'warn']:
            self.logger.warning(f"[Aera-AI] {title}: {message}")
        elif title.lower() in ['debug']:
            self.logger.debug(f"[Aera-AI] {title}: {message}")
        else:
            self.logger.info(f"[Aera-AI] {title}: {message}")
    
    def is_sql_valid(self, sql: str) -> bool:
        """
        Custom SQL validation with Aera-AI specific rules.
        
        Override this method to implement custom SQL validation logic
        specific to your business requirements.
        """
        try:
            # Call parent validation first
            is_valid = super().is_sql_valid(sql)
            
            # Add custom validation logic here
            if is_valid:
                # Example: Check for Aera-specific SQL patterns
                if self._has_aera_specific_patterns(sql):
                    self.log(f"SQL contains Aera-specific patterns: {sql[:100]}...", "Debug")
            
            return is_valid
            
        except Exception as e:
            self.log(f"SQL validation error: {e}", "Error")
            return False
    
    def _has_aera_specific_patterns(self, sql: str) -> bool:
        """Check if SQL contains Aera-specific patterns."""
        # Add your custom pattern matching logic here
        aera_patterns = [
            # Example patterns - customize based on your needs
            'aera_',
            'business_analytics',
            'customer_insights'
        ]
        
        sql_lower = sql.lower()
        return any(pattern in sql_lower for pattern in aera_patterns)
    
    def generate_sql(self, question: str, **kwargs) -> str:
        """
        Enhanced SQL generation with Aera-AI specific context.
        
        This method uses a custom approach where:
        - DDL and Documentation are ALWAYS included in system instructions (no vector search)
        - Only SQL queries use vector search for contextual retrieval
        
        This ensures comprehensive schema and documentation context while maintaining
        relevant SQL examples through RAG.
        """
        try:
            if self.debug_config.get('embedding_debug', False):
                self.log(f"🚀 Starting SQL generation with custom DDL/Documentation strategy", "Debug")
                self.log(f"🚀 Question: {question}", "Debug")
            
            # Add custom pre-processing
            enhanced_question = self._enhance_question_with_context(question)
            
            # Log the strategy being used
            if self.debug_config.get('embedding_debug', False):
                self.log(f"🚀 Strategy: ALL DDL + ALL Documentation + Vector-searched SQL examples", "Debug")
            
            # Call parent method - this will use our overridden get_related_ddl and get_related_documentation
            sql = super().generate_sql(enhanced_question, **kwargs)
            
            # Add custom post-processing
            sql = self._post_process_sql(sql, question)
            
            if self.debug_config.get('embedding_debug', False):
                self.log(f"🚀 SQL generation completed successfully", "Debug")
            
            return sql
            
        except Exception as e:
            self.log(f"SQL generation error: {e}", "Error")
            raise
    
    def _enhance_question_with_context(self, question: str) -> str:
        """Enhance question with Aera-AI specific context."""
        # Add business context, domain knowledge, etc.
        # This is where you can inject Aera-specific context
        
        enhanced = question
        
        # Example: Add business context
        if self.aera_config.get('add_business_context', False):
            business_context = self.aera_config.get('business_context', '')
            if business_context:
                enhanced = f"{business_context}\n\nQuestion: {question}"
        
        return enhanced
    
    def _post_process_sql(self, sql: str, original_question: str) -> str:
        """Post-process generated SQL with Aera-AI specific logic."""
        # Add any custom SQL post-processing here
        # For example:
        # - Add specific WHERE clauses
        # - Apply business rules
        # - Optimize for Aera's data model
        
        return sql
    
    def get_all_ddl(self, **kwargs) -> List[str]:
        """
        Get all DDL statements from the vector store.
        This bypasses vector search and returns all DDL content.
        """
        try:
            # Get all DDL data from ChromaDB
            ddl_data = self.ddl_collection.get()
            
            if ddl_data is None or not ddl_data.get("documents"):
                return []
            
            # Extract all DDL documents
            all_ddl = ddl_data["documents"]
            
            if self.debug_config.get('embedding_debug', False):
                self.log(f"📋 Retrieved all DDL statements: {len(all_ddl)} items", "Debug")
                if self.debug_config.get('vanna_verbose', False):
                    for i, ddl in enumerate(all_ddl):
                        self.log(f"📋 DDL {i+1}: {ddl[:200]}...", "Debug")
            
            return all_ddl
            
        except Exception as e:
            self.log(f"Error retrieving all DDL: {e}", "Error")
            return []
    
    def get_all_documentation(self, **kwargs) -> List[str]:
        """
        Get all documentation from the vector store.
        This bypasses vector search and returns all documentation content.
        """
        try:
            # Get all documentation data from ChromaDB
            doc_data = self.documentation_collection.get()
            
            if doc_data is None or not doc_data.get("documents"):
                return []
            
            # Extract all documentation documents
            all_docs = doc_data["documents"]
            
            if self.debug_config.get('embedding_debug', False):
                self.log(f"📚 Retrieved all documentation: {len(all_docs)} items", "Debug")
                if self.debug_config.get('vanna_verbose', False):
                    for i, doc in enumerate(all_docs):
                        self.log(f"📚 Documentation {i+1}: {doc[:200]}...", "Debug")
            
            return all_docs
            
        except Exception as e:
            self.log(f"Error retrieving all documentation: {e}", "Error")
            return []

    def get_related_ddl(self, question: str, **kwargs) -> List[str]:
        """
        Override to always return all DDL instead of vector search results.
        This ensures DDL is always included in system instructions.
        """
        if self.debug_config.get('embedding_debug', False):
            self.log(f"🔍 DDL Strategy: Returning ALL DDL (bypassing vector search for question: {question})", "Debug")
        
        # Always return all DDL instead of doing vector search
        result = self.get_all_ddl(**kwargs)
        
        if self.debug_config.get('embedding_debug', False):
            self.log(f"🔍 DDL Results: {len(result) if result else 0} items (all DDL)", "Debug")
        
        return result
    
    def get_related_documentation(self, question: str, **kwargs) -> List[str]:
        """
        Override to always return all documentation instead of vector search results.
        This ensures documentation is always included in system instructions.
        """
        if self.debug_config.get('embedding_debug', False):
            self.log(f"🔍 Documentation Strategy: Returning ALL documentation (bypassing vector search for question: {question})", "Debug")
        
        # Always return all documentation instead of doing vector search
        result = self.get_all_documentation(**kwargs)
        
        if self.debug_config.get('embedding_debug', False):
            self.log(f"🔍 Documentation Results: {len(result) if result else 0} items (all documentation)", "Debug")
        
        return result
    
    def train(self, **kwargs):
        """
        Enhanced training with Aera-AI specific logging and validation.
        """
        try:
            self.log("Starting training process with Aera-AI enhancements", "Info")
            
            # Add custom pre-training logic
            self._pre_training_validation(**kwargs)
            
            # Call parent training method
            result = super().train(**kwargs)
            
            # Add custom post-training logic
            self._post_training_processing(result, **kwargs)
            
            return result
            
        except Exception as e:
            self.log(f"Training error: {e}", "Error")
            raise
    
    def _pre_training_validation(self, **kwargs):
        """Validate training parameters before training."""
        # Add custom validation logic here
        pass
    
    def _post_training_processing(self, result, **kwargs):
        """Process training results after training."""
        # Add custom post-training logic here
        self.log("Training completed successfully", "Info")