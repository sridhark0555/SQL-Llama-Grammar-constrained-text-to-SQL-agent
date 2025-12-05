# Quick Start Guide - SQL-Llama Agent

This guide will walk you through executing the SQL-Llama agent from start to finish.

## Prerequisites

- Python 3.10 or higher
- CUDA-capable GPU (recommended for training and inference)
- AWS account (for SageMaker deployment)
- HuggingFace account with access to Llama-3 models

## Step 1: Initial Setup

```bash
# Clone or navigate to the project directory
cd SQL-Llama_Agent

# Run the setup script
./setup.sh

# This will:
# - Create necessary directories (models/, data/, logs/)
# - Create .env file template
# - Install Python dependencies
```

## Step 2: Configure Environment

Edit the `.env` file with your credentials:

```bash
# Required for training:
HF_TOKEN=your_huggingface_token_here  # Get from https://huggingface.co/settings/tokens

# Required for database operations (optional for training):
DATABASE_URL=postgresql://user:password@localhost:5432/dbname

# Required for AWS deployment (optional):
AWS_ACCESS_KEY_ID=your_access_key
AWS_SECRET_ACCESS_KEY=your_secret_key
AWS_REGION=us-east-1
```

## Step 3: Download Spider Dataset

```bash
# Download the Spider dataset
python training/data_processing.py --download --output_dir data/spider
```

This will download the Spider dataset to `data/spider/` directory.

## Step 4: Fine-tune the Model

### Option A: Using Default Configuration

```bash
python training/train_qlora.py \
    --config config/config.yaml
```

### Option B: Custom Configuration

```bash
python training/train_qlora.py \
    --model_name meta-llama/Llama-3-8B \
    --dataset_path data/spider \
    --output_dir models/sql-llama-qlora \
    --use_neftune \
    --neftune_alpha 5.0
```

**Training Notes:**
- Training typically takes 6-12 hours on a single A100 GPU
- The model will be saved to `models/sql-llama-qlora/`
- Training progress will be logged to TensorBoard

## Step 5: Run Inference

### Basic SQL Generation (No Database Required)

```python
from inference.inference_engine import SQLInferenceEngine

# Initialize the engine
engine = SQLInferenceEngine(
    model_path="models/sql-llama-qlora",
    use_grammar_constraints=True
)

# Generate SQL from natural language
question = "Find all customers who placed orders in the last month"
schema = """
Table: customers
  - customer_id (INTEGER)
  - name (VARCHAR)
  - email (VARCHAR)

Table: orders
  - order_id (INTEGER)
  - customer_id (INTEGER)
  - order_date (DATE)
  - total_amount (DECIMAL)
"""

sql = engine.generate_sql(question, schema=schema)
print(f"Generated SQL: {sql}")
```

Or use the command line:

```bash
python inference/inference_engine.py \
    --model_path models/sql-llama-qlora \
    --question "Find all customers who placed orders in the last month"
```

### With Database Connection

```python
from inference.sql_agent import SQLAgent

# Initialize SQL agent with database
agent = SQLAgent(
    model_path="models/sql-llama-qlora",
    database_url="postgresql://user:password@localhost:5432/mydb",
    use_grammar_constraints=True
)

# Execute natural language query
result = agent.run("Show me the top 10 products by sales revenue")
print(result)
```

## Step 6: Evaluate the Model

```bash
python utils/evaluation.py \
    --model_path models/sql-llama-qlora \
    --test_set data/spider/validation.json \
    --database_dir data/spider/database \
    --output evaluation_results.json
```

This will compute:
- Exact Match Accuracy
- Execution Accuracy

## Step 7: Deploy to AWS SageMaker (Optional)

### Build Docker Image

```bash
# Build the Docker image
docker build -t sql-llama-sagemaker -f deployment/docker/Dockerfile .
```

### Push to Amazon ECR

```bash
# Get AWS account ID
ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
REGION=us-east-1

# Create ECR repository
aws ecr create-repository --repository-name sql-llama --region $REGION

# Login to ECR
aws ecr get-login-password --region $REGION | docker login --username AWS --password-stdin $ACCOUNT_ID.dkr.ecr.$REGION.amazonaws.com

# Tag and push image
docker tag sql-llama-sagemaker:latest $ACCOUNT_ID.dkr.ecr.$REGION.amazonaws.com/sql-llama:latest
docker push $ACCOUNT_ID.dkr.ecr.$REGION.amazonaws.com/sql-llama:latest
```

### Deploy to SageMaker

```bash
python deployment/sagemaker/deploy.py \
    --image-uri $ACCOUNT_ID.dkr.ecr.$REGION.amazonaws.com/sql-llama:latest \
    --instance-type ml.g5.2xlarge \
    --endpoint-name sql-llama-endpoint \
    --test
```

## Common Issues and Solutions

### Issue: "CUDA out of memory"
**Solution:** Reduce batch size in `config/config.yaml`:
```yaml
training:
  batch_size: 2  # Reduce from 4
  gradient_accumulation_steps: 16  # Increase from 8
```

### Issue: "HuggingFace token not found"
**Solution:** Set your token in `.env` file:
```bash
HF_TOKEN=hf_your_token_here
export HF_TOKEN  # Or add to .env file
```

### Issue: "Model not found"
**Solution:** Ensure you have access to Llama-3 models on HuggingFace:
1. Request access at https://huggingface.co/meta-llama/Llama-3-8B
2. Accept the license
3. Use your HF token

### Issue: "Outlines import error"
**Solution:** Install outlines with correct version:
```bash
pip install outlines>=0.0.30
```

## Testing the Setup

Run the example script to test your setup:

```bash
python example_usage.py
```

## Next Steps

- Experiment with different NEFTune alpha values
- Try different LoRA configurations (r, alpha)
- Fine-tune on your own database schema
- Integrate with your application using the inference engine

## Getting Help

- Check the main README.md for detailed documentation
- Review config/config.yaml for all configuration options
- Check logs/ directory for training logs

