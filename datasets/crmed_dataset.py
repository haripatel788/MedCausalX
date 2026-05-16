"""
CRMed Dataset: Causal Reasoning in Medical Imaging.

Provides:
    - Fine-grained anatomical annotations
    - Structured causal chains (A→P→Y)
    - Counterfactual variants (D_shortcut, D_partial)
"""

import os
import json
import torch
from torch.utils.data import Dataset
from PIL import Image
from typing import Dict, List, Optional, Tuple
import numpy as np
from pathlib import Path


class CRMedDataset(Dataset):
    """
    Causal reasoning dataset for medical VLM training.

    Data Format:
        {
            "image_path": str,
            "query": str,
            "bounding_boxes": List[List[float]],  # [x_min, y_min, x_max, y_max]
            "causal_chain": {
                "anatomical": str,
                "pathological": str,
                "diagnostic": str
            },
            "answer": str,
            "variant_type": str  # "causal", "shortcut", "partial"
        }
    """

    def __init__(
            self,
            data_path: str,
            image_root: str,
            processor: Optional[object] = None,
            split: str = "train",
            max_length: int = 2048,
            include_counterfactuals: bool = True,
            transform: Optional[callable] = None
    ):
        """
        Initialize CRMed dataset.

        Args:
            data_path: Path to annotation JSON
            image_root: Root directory for images
            processor: Qwen processor for multi-modal inputs
            split: Data split (train/val/test)
            max_length: Maximum sequence length
            include_counterfactuals: Include D_shortcut and D_partial
            transform: Optional image transformations
        """
        self.data_path = data_path
        self.image_root = Path(image_root)
        self.processor = processor
        self.split = split
        self.max_length = max_length
        self.include_counterfactuals = include_counterfactuals
        self.transform = transform

        # Load annotations
        self.annotations = self._load_annotations()

        # Filter by split and variant type
        self.samples = self._filter_samples()

        print(f"Loaded {len(self.samples)} samples for {split} split")

    def _load_annotations(self) -> List[Dict]:
        """Load annotation file."""
        with open(self.data_path, 'r') as f:
            data = json.load(f)

        return data

    def _filter_samples(self) -> List[Dict]:
        """Filter samples by split and variant type."""
        samples = []

        for ann in self.annotations:
            # Check split
            if ann.get("split") != self.split:
                continue

            # Check variant type
            variant = ann.get("variant_type", "causal")

            if not self.include_counterfactuals:
                if variant in ["shortcut", "partial"]:
                    continue

            samples.append(ann)

        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        """
        Get dataset item.

        Returns:
            Dictionary containing:
                - pixel_values: Image tensor
                - input_ids: Token IDs
                - attention_mask: Attention mask
                - labels: Target labels
                - bounding_boxes: Spatial annotations
        """
        sample = self.samples[idx]

        # Load and preprocess image
        image_path = self.image_root / sample["image_path"]
        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        # Construct unified sequence based on variant type
        variant = sample.get("variant_type", "causal")
        sequence = self._construct_sequence(sample, variant)

        # Process through Qwen processor if provided
        if self.processor is not None:
            # Prepare inputs
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": self._get_query_prompt(sample)}
                    ]
                }
            ]

            text = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False
            )

            # Add target sequence
            text += sequence

            # Tokenize
            encoding = self.processor(
                text=[text],
                images=[image],
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=self.max_length
            )

            # Prepare labels (mask prompt part)
            labels = encoding["input_ids"].clone()

            # Find where target sequence starts
            prompt_text = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False
            )
            prompt_ids = self.processor.tokenizer(
                prompt_text,
                return_tensors="pt"
            )["input_ids"]

            # Mask prompt tokens in labels
            labels[:, :prompt_ids.shape[1]] = -100

            return {
                "pixel_values": encoding["pixel_values"][0],
                "input_ids": encoding["input_ids"][0],
                "attention_mask": encoding["attention_mask"][0],
                "labels": labels[0],
                "bounding_boxes": torch.tensor(sample.get("bounding_boxes", [])),
                "variant_type": variant
            }
        else:
            # Return raw data
            return {
                "image": image,
                "sequence": sequence,
                "bounding_boxes": sample.get("bounding_boxes", []),
                "variant_type": variant
            }

    def _get_query_prompt(self, sample: Dict) -> str:
        """Get query prompt for sample."""
        query = sample["query"]
        return f"Question: {query}\n\nProvide causal analysis:\n"

    def _construct_sequence(self, sample: Dict, variant: str) -> str:
        """
        Construct training sequence based on variant type.

        Formats:
            - causal: <CAUSAL> R_gold Answer: {answer}
            - shortcut/partial: <CAUSAL> R_biased <VERIFY> R_gold Answer: {answer}
        """
        causal_chain = sample["causal_chain"]
        answer = sample["answer"]

        # Build reasoning text
        reasoning = (
            f"<ANATOMICAL>\n{causal_chain['anatomical']}\n\n"
            f"<PATHOLOGICAL>\n{causal_chain['pathological']}\n\n"
            f"<DIAGNOSTIC>\n{causal_chain['diagnostic']}\n\n"
        )

        if variant == "causal":
            # Gold standard sequence
            sequence = (
                f"<CAUSAL>\n"
                f"{reasoning}"
                f"Answer: {answer}"
            )
        else:
            # Counterfactual sequence with verification
            # Get biased reasoning from variant-specific field
            biased_reasoning = sample.get("biased_reasoning", reasoning)

            sequence = (
                f"<CAUSAL>\n"
                f"{biased_reasoning}\n\n"
                f"<VERIFY>\n"
                f"{reasoning}"
                f"Answer: {answer}"
            )

        return sequence

    def get_sample_by_id(self, sample_id: str) -> Optional[Dict]:
        """Get sample by ID."""
        for sample in self.samples:
            if sample.get("id") == sample_id:
                return sample
        return None

    def get_statistics(self) -> Dict:
        """Compute dataset statistics."""
        stats = {
            "total_samples": len(self.samples),
            "variant_distribution": {},
            "modality_distribution": {},
            "avg_chain_length": 0.0
        }

        # Count variants
        for sample in self.samples:
            variant = sample.get("variant_type", "causal")
            stats["variant_distribution"][variant] = \
                stats["variant_distribution"].get(variant, 0) + 1

            modality = sample.get("modality", "unknown")
            stats["modality_distribution"][modality] = \
                stats["modality_distribution"].get(modality, 0) + 1

        # Compute average chain length
        chain_lengths = []
        for sample in self.samples:
            chain = sample.get("causal_chain", {})
            length = sum(len(v.split()) for v in chain.values())
            chain_lengths.append(length)

        if chain_lengths:
            stats["avg_chain_length"] = np.mean(chain_lengths)

        return stats


class CRMedCollator:
    """
    Data collator for CRMed dataset.
    Handles batching of multi-modal inputs.
    """

    def __init__(
            self,
            processor: object,
            pad_token_id: int = 0,
            label_pad_token_id: int = -100
    ):
        """
        Initialize collator.

        Args:
            processor: Qwen processor
            pad_token_id: Padding token ID
            label_pad_token_id: Label padding token ID
        """
        self.processor = processor
        self.pad_token_id = pad_token_id
        self.label_pad_token_id = label_pad_token_id

    def __call__(self, features: List[Dict]) -> Dict[str, torch.Tensor]:
        """
        Collate batch.

        Args:
            features: List of dataset items

        Returns:
            Batched dictionary
        """
        # Extract components
        pixel_values = [f["pixel_values"] for f in features]
        input_ids = [f["input_ids"] for f in features]
        attention_mask = [f["attention_mask"] for f in features]
        labels = [f["labels"] for f in features]

        # Stack pixel values
        pixel_values = torch.stack(pixel_values)

        # Pad sequences
        max_len = max(ids.shape[0] for ids in input_ids)

        input_ids_padded = []
        attention_mask_padded = []
        labels_padded = []

        for ids, mask, lbls in zip(input_ids, attention_mask, labels):
            pad_len = max_len - ids.shape[0]

            input_ids_padded.append(
                torch.cat([ids, torch.full((pad_len,), self.pad_token_id)])
            )
            attention_mask_padded.append(
                torch.cat([mask, torch.zeros(pad_len)])
            )
            labels_padded.append(
                torch.cat([lbls, torch.full((pad_len,), self.label_pad_token_id)])
            )

        return {
            "pixel_values": pixel_values,
            "input_ids": torch.stack(input_ids_padded),
            "attention_mask": torch.stack(attention_mask_padded),
            "labels": torch.stack(labels_padded)
        }