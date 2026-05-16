"""
Prepare CRMed Dataset from SA-Med2D-20M and MIMIC-CXR.
"""

import os
import sys
import json
import argparse
from pathlib import Path
from PIL import Image
import numpy as np
from tqdm import tqdm
import random

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class CRMedConstructor:
    """
    Construct CRMed dataset with causal annotations.
    """

    def __init__(
        self,
        sa_med_path: str,
        mimic_path: str,
        output_dir: str
    ):
        self.sa_med_path = Path(sa_med_path)
        self.mimic_path = Path(mimic_path)
        self.output_dir = Path(output_dir)

        # Create output directories
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "images").mkdir(exist_ok=True)

    def process_sa_med_samples(self, num_samples: int = 10000):
        """
        Process SA-Med2D-20M samples with anatomical annotations.
        """
        print(f"Processing {num_samples} samples from SA-Med2D-20M...")

        samples = []

        # Load SA-Med metadata
        metadata_path = self.sa_med_path / "metadata.json"

        if not metadata_path.exists():
            print(f"Warning: {metadata_path} not found. Creating synthetic samples.")
            return self._create_synthetic_samples(num_samples)

        with open(metadata_path, 'r') as f:
            metadata = json.load(f)

        # Process samples
        for i, item in enumerate(tqdm(metadata[:num_samples])):
            sample = self._create_crmed_sample(
                image_path=item["image_path"],
                modality=item.get("modality", "xray"),
                organ=item.get("organ", "chest"),
                finding=item.get("finding", "normal"),
                segmentation_mask=item.get("mask_path")
            )

            samples.append(sample)

        return samples

    def _create_crmed_sample(
        self,
        image_path: str,
        modality: str,
        organ: str,
        finding: str,
        segmentation_mask: str = None
    ):
        """
        Create CRMed sample with causal reasoning structure.
        """
        # Generate anatomical description
        anatomical = self._generate_anatomical_description(organ, modality)

        # Generate pathological characterization
        pathological = self._generate_pathological_description(finding, organ)

        # Generate diagnostic conclusion
        diagnostic = self._generate_diagnostic_conclusion(finding)

        # Generate query
        query = self._generate_query(organ, modality)

        # Generate answer
        answer = finding.replace("_", " ").title()

        # Extract bounding box from segmentation mask if available
        bounding_boxes = []
        if segmentation_mask:
            bounding_boxes = self._extract_bounding_boxes(segmentation_mask)

        sample = {
            "id": f"samed_{hash(image_path) % 1000000}",
            "image_path": image_path,
            "modality": modality,
            "query": query,
            "causal_chain": {
                "anatomical": anatomical,
                "pathological": pathological,
                "diagnostic": diagnostic
            },
            "answer": answer,
            "bounding_boxes": bounding_boxes,
            "variant_type": "causal",
            "split": random.choice(["train", "train", "train", "train", "train", "val", "val", "test"])  # 5:2:1 ratio
        }

        return sample

    def _generate_anatomical_description(self, organ: str, modality: str) -> str:
        """Generate anatomical localization description."""
        templates = [
            f"The image shows the {organ} region captured via {modality}. ",
            f"Anatomically, the {organ} structures are visible in this {modality} image. ",
            f"This {modality} demonstrates the {organ} anatomy with clear visualization. "
        ]
        return random.choice(templates)

    def _generate_pathological_description(self, finding: str, organ: str) -> str:
        """Generate pathological characterization."""
        if finding == "normal":
            return f"No pathological abnormalities are detected in the {organ} region. All structures appear within normal limits."
        else:
            return f"Pathological findings consistent with {finding.replace('_', ' ')} are observed in the {organ}. "

    def _generate_diagnostic_conclusion(self, finding: str) -> str:
        """Generate diagnostic conclusion."""
        if finding == "normal":
            return "Based on the anatomical and pathological analysis, the imaging findings are unremarkable. No significant abnormalities detected."
        else:
            return f"Diagnostic impression indicates {finding.replace('_', ' ')} based on the observed pathological characteristics."

    def _generate_query(self, organ: str, modality: str) -> str:
        """Generate clinical query."""
        queries = [
            f"What abnormalities are present in this {organ} {modality}?",
            f"Describe any pathological findings in this {modality} image.",
            f"What is the diagnostic impression for this {organ} image?",
            f"Are there any concerning findings in this {modality}?"
        ]
        return random.choice(queries)

    def _extract_bounding_boxes(self, mask_path: str) -> list:
        """Extract bounding boxes from segmentation mask."""
        # Placeholder - implement actual mask processing
        return [[0.2, 0.2, 0.8, 0.8]]  # Normalized coordinates

    def _create_synthetic_samples(self, num_samples: int) -> list:
        """Create synthetic samples for demonstration."""
        print("Creating synthetic samples for demonstration...")

        samples = []
        organs = ["chest", "brain", "abdomen", "spine"]
        modalities = ["xray", "ct", "mri"]
        findings = ["normal", "opacity", "mass", "fracture", "inflammation"]

        for i in range(num_samples):
            organ = random.choice(organs)
            modality = random.choice(modalities)
            finding = random.choice(findings)

            sample = self._create_crmed_sample(
                image_path=f"synthetic/{i:06d}.jpg",
                modality=modality,
                organ=organ,
                finding=finding
            )

            samples.append(sample)

        return samples

    def create_counterfactual_variants(self, samples: list) -> list:
        """
        Create counterfactual variants (D_shortcut, D_partial).
        """
        print("Creating counterfactual variants...")

        counterfactual_samples = []

        for sample in tqdm(samples[:len(samples)//3]):  # 1:3 ratio
            # Create D_shortcut variant (spatial perturbation)
            shortcut = sample.copy()
            shortcut["id"] = sample["id"] + "_shortcut"
            shortcut["variant_type"] = "shortcut"
            shortcut["biased_reasoning"] = self._perturb_anatomical(
                sample["causal_chain"]["anatomical"]
            )

            # Perturb bounding boxes
            if sample["bounding_boxes"]:
                shortcut["bounding_boxes"] = self._perturb_boxes(
                    sample["bounding_boxes"]
                )

            counterfactual_samples.append(shortcut)

            # Create D_partial variant (pathology misalignment)
            partial = sample.copy()
            partial["id"] = sample["id"] + "_partial"
            partial["variant_type"] = "partial"
            partial["biased_reasoning"] = sample["causal_chain"]["anatomical"] + "\n" + \
                self._misalign_pathology(sample["causal_chain"]["pathological"])

            counterfactual_samples.append(partial)

        return counterfactual_samples

    def _perturb_anatomical(self, anatomical: str) -> str:
        """Perturb anatomical description."""
        return anatomical.replace("clear", "unclear").replace("visible", "partially obscured")

    def _misalign_pathology(self, pathological: str) -> str:
        """Create misaligned pathological description."""
        return pathological.replace("consistent with", "inconsistent with")

    def _perturb_boxes(self, boxes: list) -> list:
        """Perturb bounding boxes."""
        perturbed = []
        for box in boxes:
            x1, y1, x2, y2 = box
            # Random shift ±50px (normalized to ±0.05)
            shift = random.uniform(-0.05, 0.05)
            perturbed.append([
                max(0, x1 + shift),
                max(0, y1 + shift),
                min(1, x2 + shift),
                min(1, y2 + shift)
            ])
        return perturbed

    def split_dataset(self, samples: list) -> dict:
        """Split dataset into train/val/test."""
        splits = {"train": [], "val": [], "test": []}

        for sample in samples:
            split = sample.get("split", "train")
            splits[split].append(sample)

        return splits

    def save_dataset(self, samples: list):
        """Save CRMed dataset to JSON files."""
        # Add counterfactual variants
        all_samples = samples + self.create_counterfactual_variants(samples)

        # Split dataset
        splits = self.split_dataset(all_samples)

        # Save splits
        for split_name, split_samples in splits.items():
            output_path = self.output_dir / f"{split_name}.json"

            with open(output_path, 'w') as f:
                json.dump(split_samples, f, indent=2)

            print(f"Saved {len(split_samples)} samples to {output_path}")

        # Save statistics
        stats = {
            "total_samples": len(all_samples),
            "train_samples": len(splits["train"]),
            "val_samples": len(splits["val"]),
            "test_samples": len(splits["test"]),
            "variant_distribution": {
                "causal": sum(1 for s in all_samples if s["variant_type"] == "causal"),
                "shortcut": sum(1 for s in all_samples if s["variant_type"] == "shortcut"),
                "partial": sum(1 for s in all_samples if s["variant_type"] == "partial")
            }
        }

        stats_path = self.output_dir / "statistics.json"
        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=2)

        print(f"\nDataset Statistics:")
        print(json.dumps(stats, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Prepare CRMed Dataset")
    parser.add_argument("--sa_med_path", type=str, required=True, help="Path to SA-Med2D-20M")
    parser.add_argument("--mimic_path", type=str, required=True, help="Path to MIMIC-CXR")
    parser.add_argument("--output_dir", type=str, default="./data/crmed", help="Output directory")
    parser.add_argument("--num_samples", type=int, default=10000, help="Number of samples")

    args = parser.parse_args()

    # Initialize constructor
    constructor = CRMedConstructor(
        sa_med_path=args.sa_med_path,
        mimic_path=args.mimic_path,
        output_dir=args.output_dir
    )

    # Process samples
    samples = constructor.process_sa_med_samples(args.num_samples)

    # Save dataset
    constructor.save_dataset(samples)

    print("\nCRMed dataset preparation complete!")


if __name__ == "__main__":
    main()