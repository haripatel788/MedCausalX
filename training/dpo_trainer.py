"""
DPO Trainer: Direct Preference Optimization with error attribution.
"""

import torch
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
from transformers import TrainingArguments
from trl import DPOTrainer as BaseDPOTrainer
from trl.trainer import disable_dropout_in_model
import numpy as np
from dataclasses import dataclass
import wandb


@dataclass
class ErrorAttributedDPOConfig:
    """Configuration for error-attributed DPO training."""
    beta: float = 0.1
    error_threshold: float = 0.7
    label_smoothing: float = 0.0
    loss_type: str = "sigmoid"
    reference_free: bool = False
    max_prompt_length: int = 512
    max_target_length: int = 1536
    generate_during_eval: bool = True


class ErrorAttributedDPOTrainer(BaseDPOTrainer):
    """
    DPO trainer with error localization and causal preference learning.
    """

    def __init__(
        self,
        model,
        ref_model=None,
        # args: TrainingArguments,
        dpo_config: ErrorAttributedDPOConfig = None,
        train_dataset=None,
        eval_dataset=None,
        tokenizer=None,
        data_collator=None,
        **kwargs
    ):
        self.dpo_config = dpo_config or ErrorAttributedDPOConfig()

        super().__init__(
            model=model,
            ref_model=ref_model,
            args=args,
            beta=self.dpo_config.beta,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=tokenizer,
            data_collator=data_collator,
            label_smoothing=self.dpo_config.label_smoothing,
            loss_type=self.dpo_config.loss_type,
            max_prompt_length=self.dpo_config.max_prompt_length,
            max_target_length=self.dpo_config.max_target_length,
            generate_during_eval=self.dpo_config.generate_during_eval,
            **kwargs
        )

        # Error localization metrics
        self.error_metrics = {
            "anatomical_errors": [],
            "pathological_errors": [],
            "diagnostic_errors": [],
            "localization_accuracy": []
        }

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs=False
    ):
        """
        Compute DPO loss with error attribution.
        """
        # Extract preference pairs
        prompt_ids = inputs["prompt_input_ids"]
        chosen_ids = inputs["chosen_input_ids"]
        rejected_ids = inputs["rejected_input_ids"]

        # Compute log probabilities
        with torch.no_grad():
            if self.ref_model is not None:
                ref_chosen_logps = self._get_batch_logps(
                    self.ref_model,
                    chosen_ids,
                    inputs.get("chosen_attention_mask"),
                    inputs.get("chosen_labels")
                )
                ref_rejected_logps = self._get_batch_logps(
                    self.ref_model,
                    rejected_ids,
                    inputs.get("rejected_attention_mask"),
                    inputs.get("rejected_labels")
                )
            else:
                ref_chosen_logps = torch.zeros_like(chosen_ids[:, 0])
                ref_rejected_logps = torch.zeros_like(rejected_ids[:, 0])

        # Policy model log probabilities
        policy_chosen_logps = self._get_batch_logps(
            model,
            chosen_ids,
            inputs.get("chosen_attention_mask"),
            inputs.get("chosen_labels")
        )
        policy_rejected_logps = self._get_batch_logps(
            model,
            rejected_ids,
            inputs.get("rejected_attention_mask"),
            inputs.get("rejected_labels")
        )

        # Localize errors in rejected trajectories
        error_positions = self._localize_errors(
            rejected_ids,
            inputs.get("ground_truth_ids")
        )

        # Apply error weighting
        error_weights = self._compute_error_weights(
            rejected_ids,
            error_positions
        )

        # Compute DPO loss with error attribution
        if self.dpo_config.loss_type == "sigmoid":
            chosen_rewards = self.dpo_config.beta * (
                policy_chosen_logps - ref_chosen_logps
            )
            rejected_rewards = self.dpo_config.beta * (
                policy_rejected_logps - ref_rejected_logps
            )

            # Apply error weighting to rejected rewards
            rejected_rewards = rejected_rewards * error_weights

            loss = -F.logsigmoid(chosen_rewards - rejected_rewards).mean()

        elif self.dpo_config.loss_type == "ipo":
            # IPO loss variant
            loss = (
                (policy_chosen_logps - ref_chosen_logps) -
                (policy_rejected_logps - ref_rejected_logps)
            ) ** 2
            loss = loss * error_weights
            loss = loss.mean()

        else:
            raise ValueError(f"Unknown loss type: {self.dpo_config.loss_type}")

        # Add causal consistency regularization
        causal_loss = self._compute_causal_preference_loss(
            model,
            chosen_ids,
            rejected_ids
        )

        total_loss = loss + 0.1 * causal_loss

        # Log metrics
        if self.state.global_step % self.args.logging_steps == 0:
            self._log_error_metrics({
                "dpo_loss": loss.item(),
                "causal_loss": causal_loss.item(),
                "chosen_rewards": chosen_rewards.mean().item(),
                "rejected_rewards": rejected_rewards.mean().item(),
                "error_weight": error_weights.mean().item()
            })

        if return_outputs:
            outputs = {
                "loss": total_loss,
                "chosen_rewards": chosen_rewards,
                "rejected_rewards": rejected_rewards,
                "error_positions": error_positions
            }
            return total_loss, outputs

        return total_loss

    def _localize_errors(
        self,
        rejected_ids: torch.Tensor,
        ground_truth_ids: Optional[torch.Tensor]
    ) -> List[int]:
        """
        Localize error positions in rejected trajectories.
        """
        error_positions = []

        if ground_truth_ids is None:
            # Use heuristic: find first divergence from special tokens
            causal_token_id = self.tokenizer.encode("<CAUSAL>", add_special_tokens=False)[0]
            verify_token_id = self.tokenizer.encode("<VERIFY>", add_special_tokens=False)[0]

            for i, seq in enumerate(rejected_ids):
                # Find transitions between reasoning stages
                causal_pos = (seq == causal_token_id).nonzero(as_tuple=True)[0]
                verify_pos = (seq == verify_token_id).nonzero(as_tuple=True)[0]

                if len(verify_pos) > 0 and len(causal_pos) > 0:
                    # Error likely between causal and verify
                    error_positions.append(causal_pos[-1].item())
                else:
                    # Default to middle of sequence
                    error_positions.append(len(seq) // 2)
        else:
            # Compute semantic similarity to find divergence
            for rej_seq, gt_seq in zip(rejected_ids, ground_truth_ids):
                divergence_point = self._find_semantic_divergence(
                    rej_seq,
                    gt_seq
                )
                error_positions.append(divergence_point)

        return error_positions

    def _find_semantic_divergence(
        self,
        seq1: torch.Tensor,
        seq2: torch.Tensor
    ) -> int:
        """
        Find point of semantic divergence between sequences.
        """
        # Decode to text for comparison
        text1 = self.tokenizer.decode(seq1, skip_special_tokens=False)
        text2 = self.tokenizer.decode(seq2, skip_special_tokens=False)

        # Split into reasoning steps
        steps1 = text1.split("<")
        steps2 = text2.split("<")

        # Find first divergent step
        for i, (s1, s2) in enumerate(zip(steps1, steps2)):
            similarity = self._compute_text_similarity(s1, s2)
            if similarity < self.dpo_config.error_threshold:
                # Map back to token position
                prefix_text = "<".join(steps1[:i])
                prefix_tokens = self.tokenizer.encode(
                    prefix_text,
                    add_special_tokens=False
                )
                return len(prefix_tokens)

        return len(seq1) // 2

    def _compute_text_similarity(self, text1: str, text2: str) -> float:
        """
        Compute semantic similarity between text segments.
        """
        # Simple Jaccard similarity
        tokens1 = set(text1.split())
        tokens2 = set(text2.split())

        if not tokens1 or not tokens2:
            return 0.0

        intersection = tokens1.intersection(tokens2)
        union = tokens1.union(tokens2)

        return len(intersection) / len(union)

    def _compute_error_weights(
        self,
        rejected_ids: torch.Tensor,
        error_positions: List[int]
    ) -> torch.Tensor:
        """
        Compute error-aware weights for rejected sequences.
        """
        batch_size = rejected_ids.shape[0]
        seq_len = rejected_ids.shape[1]
        weights = torch.ones(batch_size).to(rejected_ids.device)

        for i, error_pos in enumerate(error_positions):
            # Stronger weight near error position
            relative_pos = error_pos / seq_len

            # Gaussian weighting centered at error
            weight = 1.0 + 2.0 * np.exp(-((relative_pos - 0.5) ** 2) / 0.1)
            weights[i] = weight

        return weights

    def _compute_causal_preference_loss(
        self,
        model,
        chosen_ids: torch.Tensor,
        rejected_ids: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute preference loss for causal consistency.
        """
        # Get hidden states for causal tokens
        with torch.no_grad():
            chosen_outputs = model(
                input_ids=chosen_ids,
                output_hidden_states=True
            )
            rejected_outputs = model(
                input_ids=rejected_ids,
                output_hidden_states=True
            )

        chosen_hidden = chosen_outputs.hidden_states[-1]
        rejected_hidden = rejected_outputs.hidden_states[-1]

        # Extract causal token positions
        causal_token_id = self.tokenizer.encode("<CAUSAL>", add_special_tokens=False)[0]

        chosen_causal_mask = chosen_ids == causal_token_id
        rejected_causal_mask = rejected_ids == causal_token_id

        if chosen_causal_mask.any() and rejected_causal_mask.any():
            chosen_causal_features = chosen_hidden[chosen_causal_mask]
            rejected_causal_features = rejected_hidden[rejected_causal_mask]

            # Maximize distance between chosen and rejected causal features
            distance = F.cosine_similarity(
                chosen_causal_features.mean(dim=0),
                rejected_causal_features.mean(dim=0),
                dim=0
            )

            # Want chosen to be different from rejected
            loss = 1.0 + distance  # Minimize negative distance

            return loss

        return torch.tensor(0.0).to(model.device)

    def _log_error_metrics(self, metrics: Dict):
        """Log error-attributed metrics."""
        if wandb.run is not None:
            wandb.log({
                f"dpo/{k}": v for k, v in metrics.items()
            }, step=self.state.global_step)