"""
Evaluation Script for MedCausalX
Tests on multiple medical VQA benchmarks
"""

import argparse
import json
import torch
from pathlib import Path
from tqdm import tqdm

from models import MedCausalX, CausalTokenizer, QwenVLWrapper
from datasets import CRMedDataset
from utils import MedicalVLMMetrics


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate MedCausalX")

    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--dataset", type=str, required=True,
                        choices=["slake", "vqa-rad", "pathvqa", "pmc-vqa", "crmed"])
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--output_path", type=str, default="./results/eval_results.json")
    parser.add_argument("--batch_size", type=int, default=1)

    return parser.parse_args()


def load_model(model_path: str):
    """Load MedCausalX model and tokenizer."""
    tokenizer = CausalTokenizer(base_model_path=model_path)
    model = MedCausalX.from_pretrained(model_path)
    model.eval()

    return model, tokenizer


def evaluate_on_dataset(
        model,
        tokenizer,
        dataset,
        args
):
    """
    Run evaluation on specified dataset.
    """
    metrics_calculator = MedicalVLMMetrics()

    predictions = []
    references = []
    predicted_boxes = []
    reference_boxes = []

    print(f"Evaluating on {len(dataset)} samples...")

    for i, sample in enumerate(tqdm(dataset)):
        # Prepare input
        messages = tokenizer.format_causal_prompt(
            image_path=sample["image_path"],
            question=sample["question"],
            mode="unified"
        )

        # Generate
        with torch.no_grad():
            output = model.generate_with_causal_reflection(
                pixel_values=None,  # Will be processed by tokenizer
                input_ids=None,
                tokenizer=tokenizer.tokenizer,
                max_new_tokens=2048
            )

        pred_text = output["text"]
        ref_text = sample.get("answer", "")

        predictions.append(pred_text)
        references.append(ref_text)

        # Extract boxes if present
        wrapper = QwenVLWrapper(model_path=args.model_path)
        pred_boxes = wrapper.extract_bounding_boxes(pred_text)
        ref_boxes = sample.get("anatomical_bbox", [])

        if ref_boxes:
            ref_boxes = [ref_boxes]  # Wrap in list

        predicted_boxes.append(pred_boxes)
        reference_boxes.append(ref_boxes)

    # Compute metrics
    print("Computing metrics...")
    metrics = metrics_calculator.compute_all_metrics(
        predictions=predictions,
        references=references,
        predicted_boxes=predicted_boxes if any(predicted_boxes) else None,
        reference_boxes=reference_boxes if any(reference_boxes) else None
    )

    return metrics, predictions, references


def main():
    args = parse_args()

    # Load model
    print(f"Loading model from {args.model_path}...")
    model, tokenizer = load_model(args.model_path)

    # Load dataset
    print(f"Loading {args.dataset} dataset...")
    if args.dataset == "crmed":
        dataset = CRMedDataset(
            data_dir=args.data_dir,
            split=args.split,
            augment=False
        )
    else:
        # Load other datasets (SLAKE, VQA-RAD, etc.)
        raise NotImplementedError(f"Dataset {args.dataset} not yet implemented")

    # Evaluate
    metrics, predictions, references = evaluate_on_dataset(
        model, tokenizer, dataset, args
    )

    # Print results
    print("\n" + "=" * 50)
    print("EVALUATION RESULTS")
    print("=" * 50)
    for key, value in metrics.items():
        print(f"{key:30s}: {value:.4f}")

    # Save results
    output_dir = Path(args.output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "args": vars(args),
        "metrics": metrics,
        "predictions": predictions[:100],  # Save first 100 for inspection
        "references": references[:100]
    }

    with open(args.output_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to {args.output_path}")


if __name__ == "__main__":
    main()