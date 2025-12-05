"""
SageMaker Model Handler for SQL-Llama
"""

import os
import json
import logging
from typing import Dict, Any, Optional

from inference.inference_engine import SQLInferenceEngine

logger = logging.getLogger(__name__)


class ModelHandler:
    """SageMaker model handler for SQL-Llama"""
    
    def __init__(self):
        """Initialize model handler"""
        self.model = None
        self.initialized = False
    
    def initialize(self, context):
        """
        Initialize model during container startup
        
        Args:
            context: SageMaker context object
        """
        model_dir = context.model_dir
        model_path = os.path.join(model_dir, "model")
        
        logger.info(f"Loading model from {model_path}")
        
        # Initialize inference engine
        self.model = SQLInferenceEngine(
            model_path=model_path,
            use_grammar_constraints=True,
            device="cuda" if os.environ.get("USE_GPU", "true").lower() == "true" else "cpu"
        )
        
        self.initialized = True
        logger.info("Model initialized successfully")
    
    def preprocess(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """
        Preprocess incoming request
        
        Args:
            request: Request dictionary
        
        Returns:
            Preprocessed request
        """
        # Extract question and optional schema
        question = request.get("question", "")
        schema = request.get("schema", None)
        
        return {
            "question": question,
            "schema": schema
        }
    
    def inference(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """
        Run inference
        
        Args:
            request: Preprocessed request
        
        Returns:
            Inference result
        """
        if not self.initialized:
            raise RuntimeError("Model not initialized")
        
        question = request["question"]
        schema = request.get("schema")
        
        # Generate SQL
        sql = self.model.generate_sql(question, schema=schema)
        
        return {
            "sql": sql,
            "question": question
        }
    
    def postprocess(self, response: Dict[str, Any]) -> str:
        """
        Postprocess response
        
        Args:
            response: Inference response
        
        Returns:
            JSON string response
        """
        return json.dumps(response)


def model_fn(model_dir: str) -> ModelHandler:
    """
    Load model (SageMaker entry point)
    
    Args:
        model_dir: Directory containing model files
    
    Returns:
        Initialized model handler
    """
    handler = ModelHandler()
    
    # Create mock context
    class Context:
        def __init__(self, model_dir):
            self.model_dir = model_dir
    
    context = Context(model_dir)
    handler.initialize(context)
    
    return handler


def input_fn(request_body: str, content_type: str) -> Dict[str, Any]:
    """
    Parse input (SageMaker entry point)
    
    Args:
        request_body: Request body string
        content_type: Content type of request
    
    Returns:
        Parsed request dictionary
    """
    if content_type == "application/json":
        return json.loads(request_body)
    else:
        raise ValueError(f"Unsupported content type: {content_type}")


def predict_fn(input_data: Dict[str, Any], model: ModelHandler) -> Dict[str, Any]:
    """
    Run prediction (SageMaker entry point)
    
    Args:
        input_data: Parsed input data
        model: Model handler
    
    Returns:
        Prediction result
    """
    # Preprocess
    preprocessed = model.preprocess(input_data)
    
    # Inference
    result = model.inference(preprocessed)
    
    return result


def output_fn(prediction: Dict[str, Any], content_type: str) -> str:
    """
    Format output (SageMaker entry point)
    
    Args:
        prediction: Prediction result
        content_type: Desired content type
    
    Returns:
        Formatted output string
    """
    if content_type == "application/json":
        return json.dumps(prediction)
    else:
        raise ValueError(f"Unsupported content type: {content_type}")

