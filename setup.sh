#!/bin/bash

# Setup script for SQL-Llama Agent

set -e

echo "Setting up SQL-Llama Agent..."

# Create necessary directories
echo "Creating directories..."
mkdir -p models
mkdir -p data/spider
mkdir -p logs
mkdir -p config

# Create .env file if it doesn't exist
if [ ! -f .env ]; then
    echo "Creating .env file from template..."
    cat > .env << EOF
# AWS Configuration
AWS_ACCESS_KEY_ID=your_access_key
AWS_SECRET_ACCESS_KEY=your_secret_key
AWS_REGION=us-east-1
AWS_SAGEMAKER_ROLE=arn:aws:iam::account-id:role/SageMakerRole

# Model Configuration
MODEL_NAME=meta-llama/Llama-3-8B
MODEL_PATH=models/sql-llama-qlora
HF_TOKEN=your_huggingface_token

# Database Configuration
DATABASE_URL=postgresql://user:password@localhost:5432/dbname

# Training Configuration
OUTPUT_DIR=models/sql-llama-qlora
DATA_DIR=data/spider

# Inference Configuration
MAX_TOKENS=512
TEMPERATURE=0.1
TOP_P=0.95

# SageMaker Configuration
SAGEMAKER_INSTANCE_TYPE=ml.g5.2xlarge
SAGEMAKER_ENDPOINT_NAME=sql-llama-endpoint
EOF
    echo ".env file created. Please update it with your credentials."
else
    echo ".env file already exists."
fi

# Install Python dependencies
echo "Installing Python dependencies..."
pip install -r requirements.txt

echo ""
echo "Setup complete!"
echo ""
echo "Next steps:"
echo "1. Update .env file with your credentials"
echo "2. Download Spider dataset: python training/data_processing.py --download"
echo "3. Train the model: python training/train_qlora.py"
echo "4. Run inference: python inference/inference_engine.py --model_path models/sql-llama-qlora --question 'Your question here'"

