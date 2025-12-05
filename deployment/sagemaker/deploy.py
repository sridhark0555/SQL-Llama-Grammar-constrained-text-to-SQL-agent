"""
Deploy SQL-Llama model to AWS SageMaker
"""

import argparse
import boto3
import sagemaker
from sagemaker.huggingface import HuggingFaceModel
from sagemaker.predictor import Predictor
import json


def deploy_model(
    image_uri: str,
    instance_type: str = "ml.g5.2xlarge",
    endpoint_name: str = "sql-llama-endpoint",
    role: str = None,
    region: str = "us-east-1"
):
    """
    Deploy model to SageMaker
    
    Args:
        image_uri: ECR image URI
        instance_type: SageMaker instance type
        endpoint_name: Name for the endpoint
        role: IAM role ARN (if None, will use default)
        region: AWS region
    """
    # Initialize SageMaker session
    sess = sagemaker.Session()
    
    if role is None:
        # Get default role
        role = sagemaker.get_execution_role()
    
    # Create model
    model = HuggingFaceModel(
        image_uri=image_uri,
        role=role,
        env={
            "HF_MODEL_ID": "meta-llama/Llama-3-8B",
            "SM_MODEL_DIR": "/opt/ml/model",
            "USE_GPU": "true"
        }
    )
    
    # Deploy to endpoint
    print(f"Deploying model to endpoint: {endpoint_name}")
    predictor = model.deploy(
        initial_instance_count=1,
        instance_type=instance_type,
        endpoint_name=endpoint_name,
        serializer=sagemaker.serializers.JSONSerializer(),
        deserializer=sagemaker.deserializers.JSONDeserializer()
    )
    
    print(f"Endpoint deployed successfully: {endpoint_name}")
    print(f"Endpoint ARN: {predictor.endpoint_name}")
    
    return predictor


def test_endpoint(endpoint_name: str, question: str):
    """
    Test deployed endpoint
    
    Args:
        endpoint_name: Name of the endpoint
        question: Test question
    """
    predictor = Predictor(
        endpoint_name=endpoint_name,
        serializer=sagemaker.serializers.JSONSerializer(),
        deserializer=sagemaker.deserializers.JSONDeserializer()
    )
    
    payload = {
        "question": question,
        "schema": None
    }
    
    response = predictor.predict(payload)
    print(f"Question: {question}")
    print(f"Generated SQL: {response.get('sql', 'N/A')}")


def main():
    parser = argparse.ArgumentParser(description="Deploy SQL-Llama to SageMaker")
    parser.add_argument("--image-uri", type=str, required=True, help="ECR image URI")
    parser.add_argument("--instance-type", type=str, default="ml.g5.2xlarge", help="Instance type")
    parser.add_argument("--endpoint-name", type=str, default="sql-llama-endpoint", help="Endpoint name")
    parser.add_argument("--role", type=str, help="IAM role ARN")
    parser.add_argument("--region", type=str, default="us-east-1", help="AWS region")
    parser.add_argument("--test", action="store_true", help="Test endpoint after deployment")
    parser.add_argument("--test-question", type=str, default="Find all customers who placed orders", help="Test question")
    
    args = parser.parse_args()
    
    # Deploy
    predictor = deploy_model(
        image_uri=args.image_uri,
        instance_type=args.instance_type,
        endpoint_name=args.endpoint_name,
        role=args.role,
        region=args.region
    )
    
    # Test if requested
    if args.test:
        test_endpoint(args.endpoint_name, args.test_question)


if __name__ == "__main__":
    main()

