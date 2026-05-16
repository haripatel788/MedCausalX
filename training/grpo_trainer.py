"""
GRPO Trainer: Group Relative Policy Optimization for causal reinforcement.
"""

import torch
import torch.nn.functional as F
from typing import Dict, List, Optional, Callable, Union
from transformers import TrainingArguments
from trl import GRPOTrainer as BaseGRPOTrainer
from trl.models import PreTrainedModelWrapper
import numpy as np
import wandb
from collections import defaultdict


class CausalGRPOTrainer(BaseGRPOTrainer):
    """
    GRPO trainer with causal reward shaping and trajectory-level optimization.
    """

    def __init__(
            self,
            model,
            args: TrainingArguments,
            train_dataset,
            eval_dataset=None,
            tokenizer=None,
            data_collator=None,
            reward_funcs: Union[Callable, List[Callable]] = None,
            group_size: int = 8,
            temperature: float = 0.7,
            top_p: float = 0.9,
            max_new_tokens: int = 512,
            stability_constant: float = 1e-8,
            causal_reward_weight: float = 0.5,
            **kwargs
    ):
        # Initialize reward functions
        if reward_funcs is None:
            reward_funcs = [self.default_causal_reward]
        elif not isinstance(reward_funcs, list):
            reward_funcs = [reward_funcs]

        super().__init__(
            model=model,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=tokenizer,
            data_collator=data_collator,
            num_sample_generations=group_size,
            **kwargs
        )

        self.reward_funcs = reward_funcs
        self.group_size = group_size
        self.temperature = temperature
        self.top_p = top_p
        self.max_new_tokens = max_new_tokens
        self.stability_constant = stability_constant
        self.causal_reward_weight = causal_reward_weight

        # Trajectory buffer for analysis
        self.trajectory_buffer = []

        # Metrics tracking
        self.reward_metrics = defaultdict(list)

    def compute_loss(
            self,
            model,
            inputs,
            return_outputs=False
    ):
        """
        Compute GRPO loss with group-relative advantages.
        """
        batch_size = inputs["input_ids"].shape[0]
        device = inputs["input_ids"].device

        # Generate group of trajectories
        trajectories = self._generate_trajectories(
            model,
            inputs,
            self.group_size
        )

        # Compute rewards for each trajectory
        rewards = self._compute_trajectory_rewards(
            trajectories,
            inputs
        )

        # Compute group-relative advantages
        advantages = self._compute_advantages(rewards)

        # Compute policy gradient loss
        loss = 0
        for i in range(batch_size):
            for j in range(self.group_size):
                trajectory = trajectories[i * self.group_size + j]
                advantage = advantages[i * self.group_size + j]

                # Get log probabilities
                log_probs = self._get_trajectory_logprobs(
                    model,
                    trajectory["generated_ids"],
                    trajectory["attention_mask"]
                )

                # Policy gradient with advantage
                loss -= advantage * log_probs.mean()

        loss = loss / (batch_size * self.group_size)

        # Add entropy regularization
        entropy = self._compute_entropy(model, trajectories)
        loss = loss - 0.01 * entropy

        # Log metrics
        if self.state.global_step % self.args.logging_steps == 0:
            self._log_grpo_metrics({
                "loss": loss.item(),
                "mean_reward": rewards.mean().item(),
                "std_reward": rewards.std().item(),
                "mean_advantage": advantages.mean().item(),
                "entropy": entropy.item()
            })

        if return_outputs:
            outputs = {
                "loss": loss,
                "rewards": rewards,
                "advantages": advantages,
                "trajectories": trajectories
            }
            return loss, outputs

        return loss

    def _generate_trajectories(
            self,
            model,
            inputs: Dict,
            num_samples: int
    ) -> List[Dict]:
        """
        Generate multiple trajectory samples per input.
        """
        trajectories = []
        batch_size = inputs["input_ids"].shape[0]

        for i in range(batch_size):
            # Extract single example
            prompt_ids = inputs["input_ids"][i:i + 1]
            pixel_values = inputs.get("pixel_values")
            if pixel_values is not None:
                pixel_values = pixel_values[i:i + 1]

            for j in range(num_samples):
                # Generate with sampling
                with torch.no_grad():
                    generated = model.generate(
                        input_ids=prompt_ids,
                        pixel_values=pixel_values,
                        max_new_tokens=self.max_new_tokens,
                        temperature=self.temperature,
                        top_p=self.top_p,
                        do_sample=True,
                        pad_token_id=self.tokenizer.pad_token_id,
                        eos_token_id=self.tokenizer.eos_token_id
                    )

                # Store trajectory
                trajectory = {
                    "prompt_ids": prompt_ids,
                    "generated_ids": generated,
                    "attention_mask": (generated != self.tokenizer.pad_token_id).long(),
                    "pixel_values": pixel_values,
                    "sample_idx": i,
                    "generation_idx": j
                }

                # Decode for analysis
                trajectory["text"] = self.tokenizer.decode(
                    generated[0],
                    skip_special_tokens=False
                )

                trajectories.append(trajectory)

        return trajectories

    def _compute_trajectory_rewards(
            self,
            trajectories: List[Dict],
            inputs: Dict
    ) -> torch.Tensor:
        """
        Compute composite rewards for trajectories.
        """
        rewards = []

        for trajectory in trajectories:
            # Compute rewards from each function
            trajectory_rewards = []

            for reward_func in self.reward_funcs:
                r = reward_func(
                    trajectory=trajectory,
                    ground_truth=inputs.get("labels"),
                    tokenizer=self.tokenizer
                )
                trajectory_rewards.append(r)

            # Combine rewards
            total_reward = sum(trajectory_rewards) / len(trajectory_rewards)

            # Add causal consistency reward
            causal_reward = self._compute_causal_reward(trajectory)
            total_reward = (
                    total_reward * (1 - self.causal_reward_weight) +
                    causal_reward * self.causal_reward_weight
            )

            rewards.append(total_reward)

        return torch.tensor(rewards).to(trajectories[0]["generated_ids"].device)

    def _compute_causal_reward(self, trajectory: Dict) -> float:
        """
        Compute causal consistency reward for trajectory.
        """
        text = trajectory["text"]
        reward = 0.0

        # Check for causal structure
        has_causal = "<CAUSAL>" in text
        has_anatomical = "<ANATOMICAL>" in text
        has_pathological = "<PATHOLOGICAL>" in text
        has_diagnostic = "<DIAGNOSTIC>" in text
        has_verify = "<VERIFY>" in text

        # Reward proper token usage
        if has_causal:
            reward += 0.2
        if has_anatomical and has_causal:
            reward += 0.2
        if has_pathological and has_anatomical:
            reward += 0.2
        if has_diagnostic and has_pathological:
            reward += 0.2
        if has_verify and has_causal:
            reward += 0.2

        # Check ordering (A before P before Y)
        if has_anatomical and has_pathological:
            anat_pos = text.index("<ANATOMICAL>")
            path_pos = text.index("<PATHOLOGICAL>")
            if anat_pos < path_pos:
                reward += 0.3

        if has_pathological and has_diagnostic:
            path_pos = text.index("<PATHOLOGICAL>")
            diag_pos = text.index("<DIAGNOSTIC>")
            if path_pos < diag_pos:
                reward += 0.3

        # Penalize incomplete chains
        if has_causal and not (has_anatomical or has_pathological):
            reward -= 0.2

        return reward

    def _compute_advantages(self, rewards: torch.Tensor) -> torch.Tensor:
        """
        Compute group-relative advantages.
        """
        batch_size = len(rewards) // self.group_size
        advantages = torch.zeros_like(rewards)

        for i in range(batch_size):
            start_idx = i * self.group_size
            end_idx = (i + 1) * self.group_size
            group_rewards = rewards[start_idx:end_idx]

            # Compute group statistics
            mean_reward = group_rewards.mean()
            std_reward = group_rewards.std() + self.stability_constant

            # Normalize advantages
            group_advantages = (group_rewards - mean_reward) / std_reward
            advantages[start_idx:end_idx] = group_advantages

        return advantages

    def _get_trajectory_logprobs(
            self,
            model,
            generated_ids: torch.Tensor,
            attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute log probabilities for generated trajectory.
        """
        with torch.no_grad():
            outputs = model(
                input_ids=generated_ids,
                attention_mask=attention_mask,
                return_dict=True
            )
            logits = outputs.logits

        # Shift for autoregressive
        shifted_logits = logits[..., :-1, :].contiguous()
        shifted_labels = generated_ids[..., 1:].contiguous()

        # Compute log probs
        log_probs = F.log_softmax(shifted_logits, dim=-1)

        # Gather log probs for generated tokens
        gathered_log_probs = torch.gather(
            log_probs,
            dim=-1,
            index=shifted_labels.unsqueeze(-1)
        ).squeeze(-1)

        # Mask padding
        mask = attention_mask[..., 1:].bool()
        gathered_log_probs = gathered_log_probs * mask

        return gathered_log_probs.sum(dim=-1)

    def _compute_entropy(
            self,
            model,
            trajectories: List[Dict]
    ) -> torch.Tensor:
        """
        Compute entropy regularization.
        """
        total_entropy = 0

        for trajectory in trajectories:
            with torch.no_grad():
                outputs = model(
                    input_ids=trajectory["generated_ids"],
                    attention_mask=trajectory["attention_mask"],
                    return_dict=True
                )
                logits = outputs.logits

            # Compute entropy
            probs = F.softmax(logits, dim=-1)
            log_probs = F.log_softmax(logits, dim=-1)
            entropy = -(probs * log_probs).sum(dim=-1)

            # Mask padding
            mask = trajectory["attention_mask"].bool()
            entropy = entropy * mask

            total_entropy += entropy.mean()

        return total_entropy / len(trajectories)

    def default_causal_reward(
            self,
            trajectory: Dict,
            ground_truth: Optional[torch.Tensor],
            tokenizer
    ) -> float:
        """
        Default reward function for causal reasoning.
        """
        text = trajectory["text"]

        # Basic accuracy reward
        if ground_truth is not None:
            decoded_gt = tokenizer.decode(ground_truth[trajectory["sample_idx"]])

            # Check if answer matches
            if "Answer:" in text and "Answer:" in decoded_gt:
                pred_answer = text.split("Answer:")[-1].strip()[:50]
                gt_answer = decoded_gt.split("Answer:")[-1].strip()[:50]

                # Simple similarity
                pred_tokens = set(pred_answer.lower().split())
                gt_tokens = set(gt_answer.lower().split())

                if pred_tokens and gt_tokens:
                    overlap = len(pred_tokens & gt_tokens)
                    union = len(pred_tokens | gt_tokens)
                    accuracy_reward = overlap / union
                else:
                    accuracy_reward = 0.0
            else:
                accuracy_reward = 0.0
        else:
            accuracy_reward = 0.5

        # Format reward
        format_reward = 0.0
        if "<CAUSAL>" in text and "<ANATOMICAL>" in text:
            format_reward += 0.5
        if "<PATHOLOGICAL>" in text and "<DIAGNOSTIC>" in text:
            format_reward += 0.5

        return accuracy_reward * 0.7 + format_reward * 0.3

    def _log_grpo_metrics(self, metrics: Dict):
        """Log GRPO training metrics."""
        if wandb.run is not None:
            wandb.log({
                f"grpo/{k}": v for k, v in metrics.items()
            }, step=self.state.global_step)

        # Store for analysis
        for k, v in metrics.items():
            self.reward_metrics[k].append(v)