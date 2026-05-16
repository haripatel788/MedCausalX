"""
Inference Script for MedCausalX.
"""

import os
import sys
import argparse
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import MedCausalX


def main():
    parser = argparse.ArgumentParser(description="Run MedCausalX inference")
    parser.add_argument("--checkpoint", type=str, required=True, help="Model checkpoint")
    parser.add_argument("--image", type=str, required=True, help="Path to medical image")
    parser.add_argument("--query", type=str, required=True, help="Clinical question")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")
    parser.add_argument("--top_p", type=float, default=0.9, help="Nucleus sampling p")
    parser.add_argument("--max_tokens", type=int, default=2048, help="Max tokens to generate")

    args = parser.parse_args()

    # Load model
    print(f"Loading MedCausalX from {args.checkpoint}...")
    model = MedCausalX.from_pretrained(args.checkpoint)
    model.model.eval()

    # Load image
    print(f"Loading image from {args.image}...")
    image = Image.open(args.image).convert("RGB")

    # Run inference
    print("\nPerforming causal diagnosis...\n")
    result = model.diagnose(
        image=image,
        query=args.query,
        return_reasoning=True,
        temperature=args.temperature,
        top_p=args.top_p,
        max_new_tokens=args.max_tokens
    )

    # Display results
    print("="*60)
    print("CAUSAL REASONING ANALYSIS")
    print("="*60)

    if result.get("anatomical"):
        print("\n🔍 ANATOMICAL LOCALIZATION:")
        print("-"*60)
        print(result["anatomical"])

    if result.get("pathological"):
        print("\n🩺 PATHOLOGICAL CHARACTERIZATION:")
        print("-"*60)
        print(result["pathological"])

    if result.get("diagnostic"):
        print("\n⚕️  DIAGNOSTIC REASONING:")
        print("-"*60)
        print(result["diagnostic"])

    if result.get("verification"):
        print("\n✓ VERIFICATION:")
        print("-"*60)
        print(result["verification"])

    print("\n" + "="*60)
    print("FINAL ANSWER:")
    print("="*60)
    print(result.get("answer", "No answer generated"))
    print("="*60 + "\n")

    # Display causal chain
    print("CAUSAL CHAIN:")
    print(result["causal_chain"])
    print()


if __name__ == "__main__":
    main()