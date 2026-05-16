"""
Causal SFT Trainer: Supervised fine-tuning with causal decomposition.
"""

import torch
import torch.nn.functional as F
from typing import Dict, List, Optional, Union
from transformers import TrainingArguments
from trl import SFTTrainer
from trl.trainer import ConstantLengthDataset
import wandb
from pathlib import Path


class CausalSFTTrainer(SFTTrainer):
    """
    SFT trainer with causal factorization objectives.
    """

    def __init__(
            self,
            model,
            args: TrainingArguments,
            train_dataset,
            eval_dataset=None,
            tokenizer=None,
            data_collator=None,
            causal_weight: float = 0.5,
            anatomical_weight: float = 0.2,
            pathological_weight: float = 0.2,
            diagnostic_weight: float = 0.1,
            max_seq_length: int = 2048,
            packing: bool = True,
            **kwargs
    ):
        super().__init__(
            model=model,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=tokenizer,
            data_collator=data_collator,
            max_seq_length=max_seq_length,
            packing=packing,
            **kwargs
        )

        self.causal_weight = causal_weight
        self.anatomical_weight = anatomical_weight
        self.pathological_weight = pathological_weight
        self.diagnostic_weight = diagnostic_weight

        # Track causal metrics
        self.causal_metrics = {
            "anatomical_acc": [],
            "pathological_acc": [],
            "diagnostic_acc": [],
            "causal_consistency": []
        }

    def compute_loss(
            self,
            model,
            inputs,
            return_outputs=False
    ):
        """
        Compute loss with causal decomposition objectives.
        """
        # Get model outputs
        outputs = model(
            pixel_values=inputs.get("pixel_values"),
            input_ids=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask"),
            labels=inputs.get("labels"),
            causal_mode=True,
            verification_mode=False
        )

        # Standard language modeling loss
        lm_loss = outputs.get("loss", 0)

        # Causal consistency loss
        causal_loss = outputs.get("causal_loss", 0)

        # Decomposed losses for A, P, Y
        anatomical_loss = self._compute_anatomical_loss(
            outputs.get("anatomical_features"),
            inputs
        )

        pathological_loss = self._compute_pathological_loss(
            outputs.get("pathological_features"),
            inputs
        )

        diagnostic_loss = self._compute_diagnostic_loss(
            outputs.get("diagnostic_features"),
            inputs
        )

        # Combined loss
        total_loss = (
                lm_loss * (1 - self.causal_weight) +
                causal_loss * self.causal_weight +
                anatomical_loss * self.anatomical_weight +
                pathological_loss * self.pathological_weight +
                diagnostic_loss * self.diagnostic_weight
        )

        # Log metrics
        if self.state.global_step % self.args.logging_steps == 0:
            self._log_causal_metrics({
                "lm_loss": lm_loss.item() if torch.is_tensor(lm_loss) else lm_loss,
                "causal_loss": causal_loss.item() if torch.is_tensor(causal_loss) else causal_loss,
                "anatomical_loss": anatomical_loss.item(),
                "pathological_loss": pathological_loss.item(),
                "diagnostic_loss": diagnostic_loss.item()
            })

        return (total_loss, outputs) if return_outputs else total_loss

    def _compute_anatomical_loss(
            self,
            anatomical_features: Optional[torch.Tensor],
            inputs: Dict
    ) -> torch.Tensor:
        """Compute anatomical localization loss."""
        if anatomical_features is None:
            return torch.tensor(0.0).to(self.args.device)

        # Extract anatomical token positions
        anatomical_token_id = self.tokenizer.encode("<ANATOMICAL>", add_special_tokens=False)[0]
        anatomical_mask = inputs["input_ids"] == anatomical_token_id

        if not anatomical_mask.any():
            return torch.tensor(0.0).to(self.args.device)

        # Compute localization consistency
        if "bounding_boxes" in inputs:
            # Project features to spatial dimensions
            batch_size = anatomical_features.shape[0]
            spatial_features = anatomical_features.mean(dim=1)  # Average over sequence

            # Simple MSE loss with ground truth boxes
            predicted_boxes = self._features_to_boxes(spatial_features)
            gt_boxes = inputs["bounding_boxes"]

            loss = F.mse_loss(predicted_boxes, gt_boxes)

            return loss

        return torch.tensor(0.0).to(self.args.device)

    def _compute_pathological_loss(
            self,
            pathological_features: Optional[torch.Tensor],
            inputs: Dict
    ) -> torch.Tensor:
        """Compute pathological characterization loss."""
        if pathological_features is None:
            return torch.tensor(0.0).to(self.args.device)

        # Extract pathological token positions
        pathological_token_id = self.tokenizer.encode("<PATHOLOGICAL>", add_special_tokens=False)[0]
        pathological_mask = inputs["input_ids"] == pathological_token_id

        if not pathological_mask.any():
            return torch.tensor(0.0).to(self.args.device)

        # Encourage distinct pathological representations
        batch_size = pathological_features.shape[0]

        if batch_size > 1:
            # Contrastive loss between different pathologies
            features_norm = F.normalize(pathological_features.mean(dim=1), dim=-1)
            similarity_matrix = torch.matmul(features_norm, features_norm.T)

            # Penalize high similarity (encourage diversity)
            identity_mask = torch.eye(batch_size).to(self.args.device)
            loss = (similarity_matrix * (1 - identity_mask)).mean()

            return loss

        return torch.tensor(0.0).to(self.args.device)

    def _compute_diagnostic_loss(
            self,
            diagnostic_features: Optional[torch.Tensor],
            inputs: Dict
    ) -> torch.Tensor:
        """Compute diagnostic consistency loss."""
        if diagnostic_features is None:
            return torch.tensor(0.0).to(self.args.device)

        # Extract diagnostic token positions
        diagnostic_token_id = self.tokenizer.encode("<DIAGNOSTIC>", add_special_tokens=False)[0]
        diagnostic_mask = inputs["input_ids"] == diagnostic_token_id

        if not diagnostic_mask.any():
            return torch.tensor(0.0).to(self.args.device)

        # Ensure diagnostic features are consistent with labels
        if "labels" in inputs:
            # Project features to vocabulary space
            vocab_size = self.tokenizer.vocab_size
            projection = torch.nn.Linear(
                diagnostic_features.shape[-1],
                vocab_size
            ).to(self.args.device)

            logits = projection(diagnostic_features)

            # Cross-entropy with diagnostic labels
            diagnostic_positions = diagnostic_mask.nonzero(as_tuple=True)
            if len(diagnostic_positions[0]) > 0:
                diagnostic_labels = inputs["labels"][diagnostic_positions]
                diagnostic_logits = logits[diagnostic_positions]

                loss = F.cross_entropy(
                    diagnostic_logits.view(-1, vocab_size),
                    diagnostic_labels.view(-1),
                    ignore_index=-100
                )

                return loss

        return torch.tensor(0.0).to(self.args.device)

    def _features_to_boxes(self, features: torch.Tensor) -> torch.Tensor:
        """Convert features to bounding box predictions."""
        # Simple MLP projection to 4 coordinates
        box_predictor = torch.nn.Sequential(
            torch.nn.Linear(features.shape[-1], 256),
            torch.nn.ReLU(),
            torch.nn.Linear(256, 4),
            torch.nn.Sigmoid()
        ).to(features.device)

        return box_predictor(features)

    def _log_causal_metrics(self, metrics: Dict):
        """Log causal training metrics."""
        if wandb.run is not None:
            wandb.log({
                f"train/{k}": v for k, v in metrics.items()
            }, step=self.state.global_step)

        # Update tracked metrics
        if "anatomical_loss" in metrics:
            self.causal_metrics["anatomical_acc"].append(
                1.0 - min(metrics["anatomical_loss"], 1.0)
            )
        if "pathological_loss" in metrics:
            self.causal_metrics["pathological_acc"].append(
                1.0 - min(metrics["pathological_loss"], 1.0)
            )
        if "diagnostic_loss" in metrics:
            self.causal_metrics["diagnostic_acc"].append(
                1.0 - min(metrics["diagnostic_loss"], 1.0)
            )
        if "causal_loss" in metrics:
            self.causal_metrics["causal_consistency"].append(
                1.0 - min(metrics["causal_loss"], 1.0)
            )

    def evaluate(
            self,
            eval_dataset=None,
            ignore_keys=None,
            metric_key_prefix="eval"
    ):
        """Evaluate with causal metrics."""
        eval_results = super().evaluate(
            eval_dataset=eval_dataset,
            ignore_keys=ignore_keys,
            metric_key_prefix=metric_key_prefix
        )

        # Add causal metrics
        if self.causal_metrics["anatomical_acc"]:
            eval_results[f"{metric_key_prefix}_anatomical_acc"] = sum(
                self.causal_metrics["anatomical_acc"]
            ) / len(self.causal_metrics["anatomical_acc"])

        if self.causal_metrics["pathological_acc"]:
            eval_results[f"{metric_key_prefix}_pathological_acc"] = sum(
                self.causal_metrics["pathological_acc"]
            ) / len(self.causal_metrics["pathological_acc"])

        if self.causal_metrics["diagnostic_acc"]:
            eval_results[f"{metric_key_prefix}_diagnostic_acc"] = sum(
                self.causal_metrics["diagnostic_acc"]
            ) / len(self.causal_metrics["diagnostic_acc"])

        if self.causal_metrics["causal_consistency"]:
            eval_results[f"{metric_key_prefix}_causal_consistency"] = sum(
                self.causal_metrics["causal_consistency"]
            ) / len(self.causal_metrics["causal_consistency"])

        return eval_results