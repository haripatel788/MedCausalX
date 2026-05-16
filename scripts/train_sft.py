"""
Stage I: Causal SFT Training Script
Supervised fine-tuning with causal decomposition on CRMed dataset
"""

import argparse
import os
import torch
from pathlib import Path
from transformers import TrainingArguments
import yaml

from models import MedCausalX, CausalTokenizer
from datasets import CRMedDataset
from training import CausalSFTTrainer


def parse_args():
    parser = argparse.ArgumentParser(description="MedCausalX Causal SFT Training")

    parser.add_argument(
        "--config",
        type=str,
        default="configs/sft_config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        required=True,
        help="Path to CRMed dataset directory"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./outputs/sft",
        help="Output directory for checkpoints"
    )
    parser.add_argument(
        "--base_model",
        type=str,
        default="Qwen/Qwen2.5-VL-32B-Instruct",
        help="Base model path"
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="Resume from checkpoint"
    )

    return parser.parse_args()


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main():
    args = parse_args()
    config = load_config(args.config)

    # Initialize tokenizer with causal tokens
    print("Initializing tokenizer...")
    tokenizer = CausalTokenizer(
        base_model_path=args.base_model,
        add_special_tokens=True
    )

    # Initialize model
    print(f"Loading model from {args.base_model}...")
    model = MedCausalX(
        config=None,  # Will use default config
        base_model_path=args.base_model
    )

    # Resize token embeddings for new tokens
    model.base_model.resize_token_embeddings(len(tokenizer.tokenizer))

    # Load datasets
    print(f"Loading CRMed dataset from {args.data_dir}...")
    train_dataset = CRMedDataset(
        data_dir=args.data_dir,
        split="train",
        augment=True,
        factual_ratio=config.get("factual_ratio", 0.25)
    )

    eval_dataset = CRMedDataset(
        data_dir=args.data_dir,
        split="val",
        augment=False
    )

    # Training arguments
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=config.get("num_epochs", 3),
        per_device_train_batch_size=config.get("batch_size", 1),
        per_device_eval_batch_size=config.get("eval_batch_size", 1),
        gradient_accumulation_steps=config.get("gradient_accumulation_steps", 4),
        learning_rate=config.get("learning_rate", 1e-6),
        weight_decay=config.get("weight_decay", 5e-5),
        max_grad_norm=config.get("max_grad_norm", 1.0),
        warmup_steps=config.get("warmup_steps", 500),
        lr_scheduler_type="cosine",
        logging_steps=config.get("logging_steps", 10),
        save_steps=config.get("save_steps", 500),
        eval_steps=config.get("eval_steps", 500),
        evaluation_strategy="steps",
        save_strategy="steps",
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=False,
        bf16=True,
        dataloader_num_workers=4,
        remove_unused_columns=False,
        report_to=["wandb"] if config.get("use_wandb", True) else [],
        run_name=f"medcausalx_sft_{config.get('run_name', 'default')}",
        deepspeed=config.get("deepspeed_config", None)
    )

    # Initialize trainer
    print("Initializing Causal SFT Trainer...")
    trainer = CausalSFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer.tokenizer,
        causal_weight=config.get("causal_weight", 0.5),
        anatomical_weight=config.get("anatomical_weight", 0.2),
        pathological_weight=config.get("pathological_weight", 0.2),
        diagnostic_weight=config.get("diagnostic_weight", 0.1),
    )

    # Train
    print("Starting training...")
    if args.resume_from_checkpoint:
        trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    else:
        trainer.train()

    # Save final model
    print(f"Saving final model to {args.output_dir}...")
    trainer.save_model(args.output_dir)
    tokenizer.tokenizer.save_pretrained(args.output_dir)

    print("Training complete!")


if __name__ == "__main__":
    main()