"""
QLoRA Fine-tuning Script for SQL-Llama
Fine-tunes Llama-3-8B on Spider dataset using QLoRA and NEFTune
"""

import os
import argparse
import yaml
from pathlib import Path
from typing import Optional

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import load_dataset
from trl import SFTTrainer

from data_processing import process_spider_dataset, create_prompt_template
from neftune_config import apply_neftune


def load_config(config_path: str = "config/config.yaml"):
    """Load configuration from YAML file"""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def setup_model_and_tokenizer(
    model_name: str,
    config: dict,
    use_4bit: bool = True
):
    """Setup model and tokenizer with QLoRA configuration"""
    
    # Configure 4-bit quantization
    if use_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    else:
        bnb_config = None
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    
    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    
    # Prepare model for k-bit training
    model = prepare_model_for_kbit_training(model)
    
    # Configure LoRA
    lora_config = LoraConfig(
        r=config["qlora"]["r"],
        lora_alpha=config["qlora"]["alpha"],
        target_modules=config["qlora"]["target_modules"],
        lora_dropout=config["qlora"]["dropout"],
        bias=config["qlora"]["bias"],
        task_type=config["qlora"]["task_type"],
    )
    
    # Apply LoRA
    model = get_peft_model(model, lora_config)
    
    # Apply NEFTune if enabled
    if config["neftune"]["enabled"]:
        model = apply_neftune(model, alpha=config["neftune"]["alpha"])
        print(f"Applied NEFTune with alpha={config['neftune']['alpha']}")
    
    return model, tokenizer


def main():
    parser = argparse.ArgumentParser(description="Fine-tune Llama-3-8B with QLoRA on Spider dataset")
    parser.add_argument("--config", type=str, default="config/config.yaml", help="Path to config file")
    parser.add_argument("--model_name", type=str, default=None, help="Override model name from config")
    parser.add_argument("--dataset_path", type=str, default=None, help="Override dataset path from config")
    parser.add_argument("--output_dir", type=str, default=None, help="Override output directory from config")
    parser.add_argument("--use_neftune", action="store_true", help="Enable NEFTune")
    parser.add_argument("--neftune_alpha", type=float, default=None, help="NEFTune alpha parameter")
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Override config with command-line arguments
    if args.model_name:
        config["model"]["name"] = args.model_name
    if args.dataset_path:
        config["training"]["dataset_path"] = args.dataset_path
    if args.output_dir:
        config["training"]["output_dir"] = args.output_dir
    if args.use_neftune:
        config["neftune"]["enabled"] = True
    if args.neftune_alpha:
        config["neftune"]["alpha"] = args.neftune_alpha
    
    print("Configuration loaded:")
    print(f"  Model: {config['model']['name']}")
    print(f"  Dataset: {config['training']['dataset_path']}")
    print(f"  Output: {config['training']['output_dir']}")
    print(f"  NEFTune: {config['neftune']['enabled']} (alpha={config['neftune']['alpha']})")
    
    # Setup model and tokenizer
    print("\nLoading model and tokenizer...")
    model, tokenizer = setup_model_and_tokenizer(
        config["model"]["name"],
        config
    )
    
    # Process dataset
    print("\nProcessing Spider dataset...")
    dataset = process_spider_dataset(
        config["training"]["dataset_path"],
        tokenizer,
        max_length=config["model"]["max_length"]
    )
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=config["training"]["output_dir"],
        num_train_epochs=config["training"]["num_epochs"],
        per_device_train_batch_size=config["training"]["batch_size"],
        gradient_accumulation_steps=config["training"]["gradient_accumulation_steps"],
        learning_rate=config["training"]["learning_rate"],
        lr_scheduler_type=config["training"]["lr_scheduler_type"],
        warmup_steps=config["training"]["warmup_steps"],
        logging_steps=config["training"]["logging_steps"],
        save_steps=config["training"]["save_steps"],
        eval_steps=config["training"]["eval_steps"],
        evaluation_strategy="steps",
        save_total_limit=3,
        load_best_model_at_end=True,
        bf16=True,
        optim="paged_adamw_8bit",
        report_to="tensorboard",
        run_name="sql-llama-qlora",
    )
    
    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )
    
    # Trainer
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset.get("validation"),
        tokenizer=tokenizer,
        data_collator=data_collator,
        max_seq_length=config["model"]["max_length"],
        packing=False,
    )
    
    # Train
    print("\nStarting training...")
    trainer.train()
    
    # Save final model
    print(f"\nSaving model to {config['training']['output_dir']}...")
    trainer.save_model()
    tokenizer.save_pretrained(config["training"]["output_dir"])
    
    print("Training completed!")


if __name__ == "__main__":
    main()

