#!/bin/bash

# Inference script for SQL-Llama Agent

set -e

# Default values
MODEL_PATH="${MODEL_PATH:-models/sql-llama-qlora}"
QUESTION="${1:-Find all customers who placed orders}"

# Check if model exists
if [ ! -d "$MODEL_PATH" ]; then
    echo "Error: Model not found at $MODEL_PATH"
    echo "Please train the model first using: ./run_training.sh"
    exit 1
fi

echo "=========================================="
echo "SQL-Llama Inference"
echo "=========================================="
echo "Model: $MODEL_PATH"
echo "Question: $QUESTION"
echo ""

# Run inference
python inference/inference_engine.py \
    --model_path "$MODEL_PATH" \
    --question "$QUESTION"

