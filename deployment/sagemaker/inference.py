"""
SageMaker Inference Script with Speculative Decoding
"""

import os
import sys
import json
import logging
from typing import Dict, Any

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from model_handler import model_fn, input_fn, predict_fn, output_fn

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def handler(event, context):
    """
    AWS Lambda handler for SageMaker inference
    
    Args:
        event: Event data
        context: Lambda context
    
    Returns:
        Response dictionary
    """
    try:
        # Load model
        model_dir = os.environ.get("MODEL_DIR", "/opt/ml/model")
        model = model_fn(model_dir)
        
        # Parse input
        if isinstance(event, str):
            request_body = event
            content_type = "application/json"
        else:
            request_body = json.dumps(event)
            content_type = "application/json"
        
        input_data = input_fn(request_body, content_type)
        
        # Run prediction
        prediction = predict_fn(input_data, model)
        
        # Format output
        output = output_fn(prediction, "application/json")
        
        return {
            "statusCode": 200,
            "body": output
        }
    except Exception as e:
        logger.error(f"Error during inference: {e}", exc_info=True)
        return {
            "statusCode": 500,
            "body": json.dumps({"error": str(e)})
        }

