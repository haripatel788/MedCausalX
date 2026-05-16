"""
Stage II-A: Off-policy DPO Training Script
Error-attributed Direct Preference Optimization
"""

import argparse
import yaml
from transformers import TrainingArguments

from models import MedCausalX, CausalTokenizer
from datasets import CRMedDataset
from training import ErrorAttributedDPOTrainer, ErrorAttributedDPOConfig


def parse_args():
    parser = argparse.ArgumentParser(description="MedCausalX DPO Training")

    parser.add_argument("--config", type=str, default="configs/dpo_config.yaml")
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./outputs/dpo")
    parser.add_argument("--sft_model", type=str, required=True, help="Path to SFT checkpoint")
    parser.add_argument("--error_data", type=str, required=True, help="Path to collected error trajectories")

    return parser.parse_args()


def main():
    args = parse_args()

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # Load tokenizer and model
    tokenizer = CausalTokenizer(base_model_path=args.sft_model)
    model = MedCausalX.from_pretrained(args.sft_model)
    ref_model = MedCausalX.from_pretrained(args.sft_model)  # Reference model

    # Load error trajectories
    # Format: {input, rejected, chosen} pairs
    train_dataset = ...  # Load from args.error_data

    # DPO config
    dpo_config = ErrorAttributedDPOConfig(
        beta=config.get("beta", 0.1),
        error_threshold=config.get("error_threshold", 0.7),
    )

    # Training args
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=config.get("num_epochs", 2),
        per_device_train_batch_size=config.get("batch_size", 1),
        gradient_accumulation_steps=config.get("gradient_accumulation_steps", 4),
        learning_rate=config.get("learning_rate", 5e-7),
        bf16=True,
        logging_steps=10,
        save_steps=500,
        report_to=["wandb"]
    )

    # Initialize DPO trainer
    trainer = ErrorAttributedDPOTrainer(
        model=model,
        ref_model=ref_model,
        args=training_args,
        dpo_config=dpo_config,
        train_dataset=train_dataset,
        tokenizer=tokenizer.tokenizer
    )

    # Train
    trainer.train()
    trainer.save_model(args.output_dir)


if __name__ == "__main__":
    main()