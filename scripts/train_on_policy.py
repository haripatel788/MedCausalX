"""
Stage II-B: On-policy GRPO Training Script
Group Relative Policy Optimization for causal reinforcement
"""

import argparse
import yaml
from transformers import TrainingArguments

from models import MedCausalX, CausalTokenizer
from datasets import CRMedDataset
from training import CausalGRPOTrainer, CausalRewardFunctions


def parse_args():
    parser = argparse.ArgumentParser(description="MedCausalX GRPO Training")

    parser.add_argument("--config", type=str, default="configs/grpo_config.yaml")
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./outputs/grpo")
    parser.add_argument("--dpo_model", type=str, required=True)

    return parser.parse_args()


def main():
    args = parse_args()

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # Load model from DPO checkpoint
    tokenizer = CausalTokenizer(base_model_path=args.dpo_model)
    model = MedCausalX.from_pretrained(args.dpo_model)

    # Load dataset
    train_dataset = CRMedDataset(
        data_dir=args.data_dir,
        split="train"
    )

    eval_dataset = CRMedDataset(
        data_dir=args.data_dir,
        split="val"
    )

    # Initialize reward functions
    reward_funcs = CausalRewardFunctions(
        accuracy_weight=config.get("accuracy_weight", 0.5),
        causal_weight=config.get("causal_weight", 0.3),
        format_weight=config.get("format_weight", 0.2)
    )

    # Training args
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=1,  # 2000 steps as per paper
        max_steps=config.get("max_steps", 2000),
        per_device_train_batch_size=config.get("batch_size", 1),
        gradient_accumulation_steps=config.get("gradient_accumulation_steps", 4),
        learning_rate=config.get("learning_rate", 1e-6),
        bf16=True,
        logging_steps=10,
        save_steps=200,
        eval_steps=200,
        evaluation_strategy="steps",
        report_to=["wandb"]
    )

    # Initialize GRPO trainer
    trainer = CausalGRPOTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer.tokenizer,
        reward_funcs=reward_funcs,
        group_size=config.get("group_size", 8),
        temperature=config.get("temperature", 0.7),
        top_p=config.get("top_p", 0.9),
        stability_constant=config.get("stability_constant", 1e-8)
    )

    # Train
    print("Starting GRPO training...")
    trainer.train()
    trainer.save_model(args.output_dir)

    print("GRPO training complete!")


if __name__ == "__main__":
    main()