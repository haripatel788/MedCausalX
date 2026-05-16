"""
Evaluation Metrics for MedCausalX.
"""

import torch
import numpy as np
from typing import List, Dict, Optional, Tuple
from collections import defaultdict
from sklearn.metrics import f1_score, precision_score, recall_score
import re


class MedicalVQAMetrics:
    """
    Comprehensive metrics for medical VQA evaluation.
    """

    @staticmethod
    def compute_accuracy(predictions: List[str], references: List[str]) -> float:
        """Compute exact match accuracy."""
        correct = sum(
            pred.strip().lower() == ref.strip().lower()
            for pred, ref in zip(predictions, references)
        )
        return correct / len(predictions) if predictions else 0.0

    @staticmethod
    def compute_bleu_1(predictions: List[str], references: List[str]) -> float:
        """Compute BLEU-1 score."""
        scores = []

        for pred, ref in zip(predictions, references):
            pred_tokens = set(pred.lower().split())
            ref_tokens = set(ref.lower().split())

            if not pred_tokens:
                scores.append(0.0)
                continue

            overlap = len(pred_tokens & ref_tokens)
            scores.append(overlap / len(pred_tokens))

        return np.mean(scores) if scores else 0.0

    @staticmethod
    def compute_f1(predictions: List[str], references: List[str]) -> float:
        """Compute token-level F1 score."""
        scores = []

        for pred, ref in zip(predictions, references):
            pred_tokens = set(pred.lower().split())
            ref_tokens = set(ref.lower().split())

            if not pred_tokens or not ref_tokens:
                scores.append(0.0)
                continue

            overlap = len(pred_tokens & ref_tokens)
            precision = overlap / len(pred_tokens)
            recall = overlap / len(ref_tokens)

            if precision + recall == 0:
                scores.append(0.0)
            else:
                f1 = 2 * (precision * recall) / (precision + recall)
                scores.append(f1)

        return np.mean(scores) if scores else 0.0

    @staticmethod
    def compute_recall(predictions: List[str], references: List[str]) -> float:
        """Compute token-level recall."""
        scores = []

        for pred, ref in zip(predictions, references):
            pred_tokens = set(pred.lower().split())
            ref_tokens = set(ref.lower().split())

            if not ref_tokens:
                scores.append(0.0)
                continue

            overlap = len(pred_tokens & ref_tokens)
            scores.append(overlap / len(ref_tokens))

        return np.mean(scores) if scores else 0.0


class CausalReasoningMetrics:
    """
    Metrics for evaluating causal reasoning quality.
    """

    @staticmethod
    def compute_diagnostic_consistency(
        anatomical_preds: List[str],
        pathological_preds: List[str],
        diagnostic_preds: List[str]
    ) -> float:
        """
        Evaluate A→P→Y consistency.

        Checks if:
        1. Pathological findings reference anatomical structures
        2. Diagnostic conclusions reference pathological findings
        """
        consistent_count = 0

        for anat, path, diag in zip(anatomical_preds, pathological_preds, diagnostic_preds):
            # Extract key terms
            anat_terms = set(anat.lower().split())
            path_terms = set(path.lower().split())
            diag_terms = set(diag.lower().split())

            # Check A→P dependency
            ap_overlap = len(anat_terms & path_terms)

            # Check P→Y dependency
            py_overlap = len(path_terms & diag_terms)

            # Require both dependencies
            if ap_overlap >= 2 and py_overlap >= 2:
                consistent_count += 1

        return consistent_count / len(anatomical_preds) if anatomical_preds else 0.0

    @staticmethod
    def compute_hallucination_rate(
        predictions: List[str],
        valid_entities: Optional[List[List[str]]] = None
    ) -> float:
        """
        Compute hallucination rate.

        Identifies predicted entities not present in image or ground truth.
        """
        if valid_entities is None:
            # Use heuristic: check for medical terms that shouldn't appear
            invalid_terms = [
                "cancer", "tumor", "metastasis", "fracture",
                "hemorrhage", "infection", "abscess", "necrosis"
            ]

            hallucination_count = 0

            for pred in predictions:
                pred_lower = pred.lower()
                for term in invalid_terms:
                    if term in pred_lower:
                        hallucination_count += 1
                        break

            return hallucination_count / len(predictions) if predictions else 0.0

        else:
            # Compare with valid entity lists
            hallucination_count = 0

            for pred, valid in zip(predictions, valid_entities):
                pred_terms = set(pred.lower().split())
                valid_terms = set(term.lower() for term in valid)

                # Count terms not in valid set
                hallucinated = pred_terms - valid_terms

                # Remove common words
                stop_words = {"the", "a", "an", "is", "are", "in", "on", "at"}
                hallucinated = hallucinated - stop_words

                if hallucinated:
                    hallucination_count += 1

            return hallucination_count / len(predictions) if predictions else 0.0


class SpatialGroundingMetrics:
    """
    Metrics for spatial localization evaluation.
    """

    @staticmethod
    def compute_iou(
        pred_boxes: List[List[float]],
        gt_boxes: List[List[float]]
    ) -> float:
        """
        Compute IoU for bounding boxes.

        Args:
            pred_boxes: Predicted boxes [[x1,y1,x2,y2], ...]
            gt_boxes: Ground truth boxes

        Returns:
            Mean IoU
        """
        ious = []

        for pred, gt in zip(pred_boxes, gt_boxes):
            if len(pred) != 4 or len(gt) != 4:
                ious.append(0.0)
                continue

            # Extract coordinates
            px1, py1, px2, py2 = pred
            gx1, gy1, gx2, gy2 = gt

            # Compute intersection
            xi1 = max(px1, gx1)
            yi1 = max(py1, gy1)
            xi2 = min(px2, gx2)
            yi2 = min(py2, gy2)

            if xi2 < xi1 or yi2 < yi1:
                ious.append(0.0)
                continue

            intersection = (xi2 - xi1) * (yi2 - yi1)

            # Compute union
            pred_area = (px2 - px1) * (py2 - py1)
            gt_area = (gx2 - gx1) * (gy2 - gy1)
            union = pred_area + gt_area - intersection

            if union == 0:
                ious.append(0.0)
            else:
                ious.append(intersection / union)

        return np.mean(ious) if ious else 0.0

    @staticmethod
    def compute_region_accuracy(
        pred_boxes: List[List[float]],
        gt_boxes: List[List[float]],
        iou_threshold: float = 0.5
    ) -> float:
        """Compute accuracy based on IoU threshold."""
        correct = 0

        for pred, gt in zip(pred_boxes, gt_boxes):
            if len(pred) != 4 or len(gt) != 4:
                continue

            iou = SpatialGroundingMetrics.compute_iou([pred], [gt])

            if iou >= iou_threshold:
                correct += 1

        return correct / len(pred_boxes) if pred_boxes else 0.0


class ComprehensiveEvaluator:
    """
    Unified evaluator for all metrics.
    """

    def __init__(self):
        self.vqa_metrics = MedicalVQAMetrics()
        self.causal_metrics = CausalReasoningMetrics()
        self.spatial_metrics = SpatialGroundingMetrics()

    def evaluate(
        self,
        predictions: Dict[str, List],
        references: Dict[str, List]
    ) -> Dict[str, float]:
        """
        Comprehensive evaluation.

        Args:
            predictions: Dictionary with keys:
                - answers: List of predicted answers
                - anatomical: List of anatomical predictions
                - pathological: List of pathological predictions
                - diagnostic: List of diagnostic predictions
                - boxes: List of predicted boxes (optional)

            references: Dictionary with same structure

        Returns:
            Dictionary of metric scores
        """
        results = {}

        # VQA metrics
        if "answers" in predictions and "answers" in references:
            results["accuracy"] = self.vqa_metrics.compute_accuracy(
                predictions["answers"],
                references["answers"]
            )
            results["bleu_1"] = self.vqa_metrics.compute_bleu_1(
                predictions["answers"],
                references["answers"]
            )
            results["f1"] = self.vqa_metrics.compute_f1(
                predictions["answers"],
                references["answers"]
            )
            results["recall"] = self.vqa_metrics.compute_recall(
                predictions["answers"],
                references["answers"]
            )

        # Causal reasoning metrics
        if all(k in predictions for k in ["anatomical", "pathological", "diagnostic"]):
            results["diagnostic_consistency"] = self.causal_metrics.compute_diagnostic_consistency(
                predictions["anatomical"],
                predictions["pathological"],
                predictions["diagnostic"]
            )
            results["hallucination_rate"] = self.causal_metrics.compute_hallucination_rate(
                predictions["answers"]
            )

        # Spatial grounding metrics
        if "boxes" in predictions and "boxes" in references:
            results["iou"] = self.spatial_metrics.compute_iou(
                predictions["boxes"],
                references["boxes"]
            )
            results["region_accuracy"] = self.spatial_metrics.compute_region_accuracy(
                predictions["boxes"],
                references["boxes"]
            )

        return results

    def print_results(self, results: Dict[str, float]):
        """Print formatted results."""
        print("\n" + "="*50)
        print("Evaluation Results")
        print("="*50)

        for metric, score in sorted(results.items()):
            print(f"{metric:30s}: {score:6.2%}")

        print("="*50 + "\n")