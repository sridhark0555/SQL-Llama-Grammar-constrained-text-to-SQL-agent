#!/bin/bash

# Training script for SQL-Llama Agent

set -e

echo "=========================================="
echo "SQL-Llama Training Script"
echo "=========================================="

# Check if .env exists
if [ ! -f .env ]; then
    echo "Error: .env file not found. Run ./setup.sh first."
    exit 1
fi

# Load environment variables
export $(cat .env | grep -v '^#' | xargs)

# Check if dataset exists
if [ ! -f "data/spider/train.json" ]; then
    echo "Spider dataset not found. Downloading..."
    python training/data_processing.py --download --output_dir data/spider
fi

# Check if model directory exists
if [ ! -d "models/sql-llama-qlora" ]; then
    mkdir -p models/sql-llama-qlora
fi

echo ""
echo "Starting training with configuration:"
echo "  Model: ${MODEL_NAME:-meta-llama/Llama-3-8B}"
echo "  Dataset: data/spider"
echo "  Output: ${OUTPUT_DIR:-models/sql-llama-qlora}"
echo "  NEFTune: Enabled (alpha=5.0)"
echo ""

# Run training
python training/train_qlora.py \
    --config config/config.yaml \
    --use_neftune \
    --neftune_alpha 5.0

echo ""
echo "Training completed! Model saved to ${OUTPUT_DIR:-models/sql-llama-qlora}"

