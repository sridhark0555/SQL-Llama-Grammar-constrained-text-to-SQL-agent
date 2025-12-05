# Execution Guide - SQL-Llama Agent

## 🚀 Quick Execution Flow

```
┌─────────────────────────────────────────────────────────────┐
│ 1. SETUP                                                    │
│    ./setup.sh                                               │
│    → Creates directories, .env file, installs dependencies  │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│ 2. CONFIGURE                                                 │
│    Edit .env file:                                           │
│    - HF_TOKEN (required for training)                        │
│    - DATABASE_URL (optional)                                 │
│    - AWS credentials (optional for deployment)                │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│ 3. DOWNLOAD DATA                                             │
│    python training/data_processing.py --download            │
│    → Downloads Spider dataset to data/spider/                │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│ 4. TRAIN MODEL                                               │
│    ./run_training.sh                                         │
│    OR                                                        │
│    python training/train_qlora.py --config config/config.yaml│
│    → Trains model, saves to models/sql-llama-qlora/          │
│    → Takes 6-12 hours on A100 GPU                            │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│ 5. RUN INFERENCE                                             │
│    Option A: Basic SQL Generation                           │
│    ./run_inference.sh "Your question here"                  │
│                                                              │
│    Option B: With Database                                  │
│    python -c "from inference.sql_agent import SQLAgent;     │
│               agent = SQLAgent(...); agent.run('question')"  │
│                                                              │
│    Option C: Python Script                                  │
│    python inference/inference_engine.py \                   │
│        --model_path models/sql-llama-qlora \                │
│        --question "Your question"                            │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│ 6. EVALUATE (Optional)                                       │
│    python utils/evaluation.py \                             │
│        --model_path models/sql-llama-qlora \                │
│        --test_set data/spider/validation.json \            │
│        --database_dir data/spider/database                  │
└─────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────┐
│ 7. DEPLOY (Optional)                                         │
│    See QUICKSTART.md for AWS SageMaker deployment steps     │
└─────────────────────────────────────────────────────────────┘
```

## 📋 Step-by-Step Commands

### Complete Setup (First Time)

```bash
# 1. Setup environment
./setup.sh

# 2. Edit .env file (add your credentials)
nano .env  # or use your preferred editor

# 3. Download dataset
python training/data_processing.py --download

# 4. Train model
./run_training.sh
```

### Running Inference (After Training)

```bash
# Simple inference
./run_inference.sh "Find all customers who placed orders"

# Or with Python
python -c "
from inference.inference_engine import SQLInferenceEngine
engine = SQLInferenceEngine(model_path='models/sql-llama-qlora')
sql = engine.generate_sql('Find all customers')
print(sql)
"
```

### With Database Connection

```bash
python -c "
from inference.sql_agent import SQLAgent
agent = SQLAgent(
    model_path='models/sql-llama-qlora',
    database_url='postgresql://user:pass@localhost/db'
)
result = agent.run('Show top 10 products')
print(result)
"
```

## 🔧 Common Execution Scenarios

### Scenario 1: Quick Test (No Training)
If you have a pre-trained model:

```bash
# Just run inference
./run_inference.sh "Your question"
```

### Scenario 2: Full Training Pipeline
```bash
./setup.sh
# Edit .env
python training/data_processing.py --download
./run_training.sh
./run_inference.sh "Test question"
```

### Scenario 3: Evaluation Only
```bash
python utils/evaluation.py \
    --model_path models/sql-llama-qlora \
    --test_set data/spider/validation.json \
    --database_dir data/spider/database
```

## ⚡ Quick Reference

| Task | Command |
|------|---------|
| Setup | `./setup.sh` |
| Download Data | `python training/data_processing.py --download` |
| Train | `./run_training.sh` |
| Inference | `./run_inference.sh "question"` |
| Evaluate | `python utils/evaluation.py --model_path models/sql-llama-qlora --test_set data/spider/validation.json --database_dir data/spider/database` |
| Deploy | See `QUICKSTART.md` section 7 |

## 🐛 Troubleshooting

### "Model not found"
- Ensure training completed: `ls models/sql-llama-qlora/`
- Check model path in command

### "CUDA out of memory"
- Reduce batch size in `config/config.yaml`
- Use smaller model or CPU inference

### "HF_TOKEN not found"
- Add `HF_TOKEN=your_token` to `.env` file
- Get token from https://huggingface.co/settings/tokens

### "Dataset not found"
- Run: `python training/data_processing.py --download`

## 📚 More Information

- **Detailed Guide**: See [QUICKSTART.md](QUICKSTART.md)
- **Configuration**: See `config/config.yaml`
- **Examples**: See `example_usage.py`

