"""
Reward functions for causal reasoning evaluation.
"""

import torch
import numpy as np
from typing import Dict, Optional, List, Tuple
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from sklearn.metrics import f1_score
import re
from bert_score import score as bert_score


class CausalRewardFunctions:
    """
    Composite reward functions for causal reasoning evaluation.
    """

    def __init__(
            self,
            accuracy_weight: float = 0.5,
            causal_weight: float = 0.3,
            format_weight: float = 0.2,
            use_llm_judge: bool = False,
            judge_model_name: str = "Qwen/Qwen2.5-72B-Instruct"
    ):
        self.accuracy_weight = accuracy_weight
        self.causal_weight = causal_weight
        self.format_weight = format_weight
        self.use_llm_judge = use_llm_judge

        if use_llm_judge:
            self._init_judge_model(judge_model_name)

    def _init_judge_model(self, model_name: str):
        """Initialize LLM judge for evaluation."""
        # This would connect to a deployed judge model
        self.judge_model_endpoint = f"http://localhost:8901/v1/completions"
        self.judge_prompt_template = """
        Evaluate the medical diagnosis reasoning:

        Question: {question}
        Response: {response}
        Ground Truth: {ground_truth}

        Score the response on:
        1. Diagnostic accuracy (0-1)
        2. Causal reasoning quality (0-1)
        3. Anatomical correctness (0-1)

        Provide scores as: accuracy=X, causal=Y, anatomical=Z
        """

    def compute_composite_reward(
            self,
            trajectory: Dict,
            ground_truth: Optional[str] = None,
            **kwargs
    ) -> float:
        """
        Compute composite reward combining multiple metrics.
        """
        # Accuracy reward
        acc_reward = self.accuracy_reward(trajectory, ground_truth, **kwargs)

        # Causal consistency reward
        causal_reward = self.causal_consistency_reward(trajectory, **kwargs)

        # Format validity reward
        format_reward = self.format_validity_reward(trajectory, **kwargs)

        # Weighted combination
        total_reward = (
                acc_reward * self.accuracy_weight +
                causal_reward * self.causal_weight +
                format_reward * self.format_weight
        )

        return total_reward

    def accuracy_reward(
            self,
            trajectory: Dict,
            ground_truth: Optional[str] = None,
            **kwargs
    ) -> float:
        """
        Compute diagnostic accuracy reward.
        """
        if ground_truth is None:
            return 0.5

        response = trajectory.get("text", "")

        # Extract answer from response
        answer_match = re.search(r"Answer:\s*(.+?)(?:\n|$)", response)
        if not answer_match:
            return 0.0

        predicted_answer = answer_match.group(1).strip().lower()

        # Extract answer from ground truth
        gt_match = re.search(r"Answer:\s*(.+?)(?:\n|$)", ground_truth)
        if not gt_match:
            ground_truth_answer = ground_truth.strip().lower()
        else:
            ground_truth_answer = gt_match.group(1).strip().lower()

        # Exact match
        if predicted_answer == ground_truth_answer:
            return 1.0

        # Partial match based on key terms
        pred_terms = set(predicted_answer.split())
        gt_terms = set(ground_truth_answer.split())

        # Remove common stop words
        stop_words = {"the", "a", "an", "is", "are", "was", "were", "of", "in", "on", "at"}
        pred_terms = pred_terms - stop_words
        gt_terms = gt_terms - stop_words

        if not gt_terms:
            return 0.0

        overlap = len(pred_terms & gt_terms)
        precision = overlap / len(pred_terms) if pred_terms else 0
        recall = overlap / len(gt_terms)

        if precision + recall == 0:
            return 0.0

        f1 = 2 * (precision * recall) / (precision + recall)

        return f1

    def causal_consistency_reward(
            self,
            trajectory: Dict,
            **kwargs
    ) -> float:
        """
        Evaluate causal reasoning consistency.
        """
        text = trajectory.get("text", "")
        reward = 0.0

        # Check for causal tokens
        has_causal = "<CAUSAL>" in text
        has_anatomical = "<ANATOMICAL>" in text
        has_pathological = "<PATHOLOGICAL>" in text
        has_diagnostic = "<DIAGNOSTIC>" in text
        has_verify = "<VERIFY>" in text

        # Basic token presence
        token_score = sum([
            has_causal * 0.2,
            has_anatomical * 0.2,
            has_pathological * 0.2,
            has_diagnostic * 0.2,
            has_verify * 0.2
        ])

        # Check causal chain coherence
        if has_anatomical and has_pathological and has_diagnostic:
            # Extract sections
            sections = self._extract_reasoning_sections(text)

            # Verify A→P dependency
            if sections["anatomical"] and sections["pathological"]:
                if self._check_dependency(
                        sections["anatomical"],
                        sections["pathological"]
                ):
                    reward += 0.3

            # Verify P→Y dependency
            if sections["pathological"] and sections["diagnostic"]:
                if self._check_dependency(
                        sections["pathological"],
                        sections["diagnostic"]
                ):
                    reward += 0.3

        # Check ordering
        if has_anatomical and has_pathological:
            anat_pos = text.index("<ANATOMICAL>")
            path_pos = text.index("<PATHOLOGICAL>")
            if anat_pos < path_pos:
                reward += 0.2

        if has_pathological and has_diagnostic:
            path_pos = text.index("<PATHOLOGICAL>")
            diag_pos = text.index("<DIAGNOSTIC>")
            if path_pos < diag_pos:
                reward += 0.2

        return min(token_score + reward, 1.0)

    def format_validity_reward(
            self,
            trajectory: Dict,
            **kwargs
    ) -> float:
        """
        Evaluate format and structure validity.
        """
        text = trajectory.get("text", "")
        score = 0.0

        # Check for required sections
        has_question = "Question:" in text
        has_answer = "Answer:" in text
        has_reasoning = "Reasoning:" in text or "<CAUSAL>" in text

        score += has_question * 0.3
        score += has_answer * 0.3
        score += has_reasoning * 0.4

        # Check for proper token closure
        open_tags = re.findall(r"<(\w+)>", text)

        # Verify balanced tags (simplified)
        if open_tags:
            expected_order = ["CAUSAL", "ANATOMICAL", "PATHOLOGICAL", "DIAGNOSTIC", "VERIFY"]
            correct_order = True

            for i in range(len(open_tags) - 1):
                if open_tags[i] in expected_order and open_tags[i + 1] in expected_order:
                    idx1 = expected_order.index(open_tags[i])
                    idx2 = expected_order.index(open_tags[i + 1])
                    if idx2 < idx1 and open_tags[i + 1] != "VERIFY":
                        correct_order = False
                        break

            if correct_order:
                score += 0.2

        # Penalize excessive length
        if len(text.split()) > 1000:
            score *= 0.8

        return min(score, 1.0)

    def grounding_iou_reward(
            self,
            trajectory: Dict,
            ground_truth_boxes: Optional[List[List[float]]] = None,
            **kwargs
    ) -> float:
        """
        Compute IoU reward for spatial grounding.
        """
        if ground_truth_boxes is None:
            return 0.5

        text = trajectory.get("text", "")

        # Extract predicted boxes from text
        predicted_boxes = self._extract_bounding_boxes(text)

        if not predicted_boxes:
            return 0.0

        # Compute IoU
        ious = []
        for pred_box in predicted_boxes:
            max_iou = 0.0
            for gt_box in ground_truth_boxes:
                iou = self._compute_box_iou(pred_box, gt_box)
                max_iou = max(max_iou, iou)
            ious.append(max_iou)

        return np.mean(ious) if ious else 0.0

    def hallucination_penalty(
            self,
            trajectory: Dict,
            valid_entities: Optional[List[str]] = None,
            **kwargs
    ) -> float:
        """
        Penalize hallucinated medical entities.
        """
        text = trajectory.get("text", "")

        if valid_entities is None:
            # Default medical terms that should not appear randomly
            invalid_terms = [
                "cancer", "tumor", "metastasis", "hemorrhage",
                "fracture", "infection", "abscess", "necrosis"
            ]
        else:
            invalid_terms = []

        penalty = 0.0
        text_lower = text.lower()

        # Check for invalid terms
        for term in invalid_terms:
            if term in text_lower:
                # Verify it's not in ground truth
                if valid_entities and term not in [e.lower() for e in valid_entities]:
                    penalty += 0.1

        # Check for specific hallucination patterns
        hallucination_patterns = [
            r"patient\s+(?:reports|complains|presents)",  # Patient history when not provided
            r"laboratory\s+(?:results|findings|values)",  # Lab results when not given
            r"previous\s+(?:imaging|scans|studies)"  # Prior studies when not mentioned
        ]

        for pattern in hallucination_patterns:
            if re.search(pattern, text_lower):
                penalty += 0.05

        return max(0, 1.0 - penalty)

    def _extract_reasoning_sections(self, text: str) -> Dict[str, str]:
        """Extract reasoning sections from response."""
        sections = {
            "anatomical": "",
            "pathological": "",
            "diagnostic": ""
        }

        # Extract anatomical section
        anat_match = re.search(
            r"<ANATOMICAL>(.*?)(?:<PATHOLOGICAL>|<DIAGNOSTIC>|$)",
            text,
            re.DOTALL
        )
        if anat_match:
            sections["anatomical"] = anat_match.group(1).strip()

        # Extract pathological section
        path_match = re.search(
            r"<PATHOLOGICAL>(.*?)(?:<DIAGNOSTIC>|$)",
            text,
            re.DOTALL
        )
        if path_match:
            sections["pathological"] = path_match.group(1).strip()

        # Extract diagnostic section
        diag_match = re.search(
            r"<DIAGNOSTIC>(.*?)(?:<VERIFY>|Answer:|$)",
            text,
            re.DOTALL
        )
        if diag_match:
            sections["diagnostic"] = diag_match.group(1).strip()

        return sections

    def _check_dependency(self, source: str, target: str) -> bool:
        """Check if target depends on source."""
        # Simple heuristic: check for term overlap
        source_terms = set(source.lower().split())
        target_terms = set(target.lower().split())

        # Remove stop words
        stop_words = {"the", "a", "an", "is", "are", "was", "were", "of", "in", "on", "at",
                      "to", "for", "with", "as", "by", "from", "this", "that", "these", "those"}

        source_terms = source_terms - stop_words
        target_terms = target_terms - stop_words

        # Check for reference
        overlap = len(source_terms & target_terms)

        if overlap >= 2:  # At least 2 shared terms
            return True

        # Check for causal keywords
        causal_keywords = ["therefore", "thus", "hence", "because", "due to", "as a result",
                           "consequently", "indicating", "suggesting", "consistent with"]

        for keyword in causal_keywords:
            if keyword in target.lower():
                return True

        return False

    def _extract_bounding_boxes(self, text: str) -> List[List[float]]:
        """Extract bounding box coordinates from text."""
        boxes = []

        # Pattern for box coordinates [x1, y1, x2, y2]
        box_pattern = r"\[(\d+(?:\.\d+)?),\s*(\d+(?:\.\d+)?),\s*(\d+(?:\.\d+)?),\s*(\d+(?:\.\d+)?)\]"

        matches = re.findall(box_pattern, text)
        for match in matches:
            box = [float(x) for x in match]
            # Normalize if needed (assume max value of 1000)
            if any(x > 1.0 for x in box):
                box = [x / 1000.0 for x in box]
            boxes.append(box)

        return boxes

    def _compute_box_iou(
            self,
            box1: List[float],
            box2: List[float]
    ) -> float:
        """Compute IoU between two boxes."""
        x1_min, y1_min, x1_max, y1_max = box1
        x2_min, y2_min, x2_max, y2_max = box2

        # Intersection
        xi_min = max(x1_min, x2_min)
        yi_min = max(y1_min, y2_min)
        xi_max = min(x1_max, x2_max)
        yi_max = min(y1_max, y2_max)

        if xi_max < xi_min or yi_max < yi_min:
            return 0.0

        intersection = (xi_max - xi_min) * (yi_max - yi_min)

        # Union
        area1 = (x1_max - x1_min) * (y1_max - y1_min)
        area2 = (x2_max - x2_min) * (y2_max - y2_min)
        union = area1 + area2 - intersection

        if union == 0:
            return 0.0

        return intersection / union