"""
Data processing utilities for Spider dataset
"""

import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple
from datasets import Dataset, load_dataset
from transformers import PreTrainedTokenizer


def download_spider_dataset(output_dir: str = "data/spider"):
    """Download Spider dataset from HuggingFace"""
    print(f"Downloading Spider dataset to {output_dir}...")
    dataset = load_dataset("spider")
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Save train and validation splits
    dataset["train"].to_json(str(output_path / "train.json"))
    dataset["validation"].to_json(str(output_path / "validation.json"))
    
    print(f"Dataset saved to {output_dir}")
    return dataset


def create_prompt_template(question: str, schema: str, examples: List[Dict] = None) -> str:
    """
    Create a prompt template for SQL generation
    
    Args:
        question: Natural language question
        schema: Database schema information
        examples: Optional few-shot examples
    
    Returns:
        Formatted prompt string
    """
    prompt = f"""You are a SQL expert. Given a database schema and a question, generate a valid SQL query.

Database Schema:
{schema}

Question: {question}

SQL Query:
"""
    
    if examples:
        prompt = "Here are some examples:\n\n"
        for ex in examples:
            prompt += f"Question: {ex['question']}\n"
            prompt += f"SQL: {ex['sql']}\n\n"
        prompt += f"\nNow, generate SQL for:\nQuestion: {question}\nSQL: "
    
    return prompt


def format_schema(schema_info: Dict) -> str:
    """Format database schema information as a string"""
    schema_str = ""
    for table_name, columns in schema_info.items():
        schema_str += f"Table: {table_name}\n"
        for col_name, col_type in columns.items():
            schema_str += f"  - {col_name} ({col_type})\n"
        schema_str += "\n"
    return schema_str


def process_spider_dataset(
    dataset_path: str,
    tokenizer: PreTrainedTokenizer,
    max_length: int = 2048
) -> Dict[str, Dataset]:
    """
    Process Spider dataset for training
    
    Args:
        dataset_path: Path to Spider dataset directory
        tokenizer: Tokenizer for encoding
        max_length: Maximum sequence length
    
    Returns:
        Dictionary with train and validation datasets
    """
    dataset_path = Path(dataset_path)
    
    # Load dataset
    if (dataset_path / "train.json").exists():
        train_data = json.load(open(dataset_path / "train.json"))
        val_data = json.load(open(dataset_path / "validation.json"))
    else:
        # Download if not exists
        dataset = download_spider_dataset(str(dataset_path))
        train_data = dataset["train"]
        val_data = dataset["validation"]
    
    def process_example(example):
        """Process a single example"""
        question = example["question"]
        sql = example["query"]
        schema = format_schema(example.get("schema", {}))
        
        # Create prompt
        prompt = create_prompt_template(question, schema)
        full_text = prompt + sql
        
        # Tokenize
        encoded = tokenizer(
            full_text,
            truncation=True,
            max_length=max_length,
            padding="max_length",
            return_tensors=None
        )
        
        # Create labels (same as input_ids for causal LM)
        encoded["labels"] = encoded["input_ids"].copy()
        
        return encoded
    
    # Process datasets
    print("Processing training data...")
    train_dataset = Dataset.from_list(train_data)
    train_dataset = train_dataset.map(
        process_example,
        remove_columns=train_dataset.column_names,
        desc="Processing train examples"
    )
    
    print("Processing validation data...")
    val_dataset = Dataset.from_list(val_data)
    val_dataset = val_dataset.map(
        process_example,
        remove_columns=val_dataset.column_names,
        desc="Processing validation examples"
    )
    
    return {
        "train": train_dataset,
        "validation": val_dataset
    }


def main():
    parser = argparse.ArgumentParser(description="Process Spider dataset")
    parser.add_argument("--download", action="store_true", help="Download Spider dataset")
    parser.add_argument("--output_dir", type=str, default="data/spider", help="Output directory")
    
    args = parser.parse_args()
    
    if args.download:
        download_spider_dataset(args.output_dir)


if __name__ == "__main__":
    main()

