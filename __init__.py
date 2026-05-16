"""
MedCausalX: Adaptive Causal Reasoning for Trustworthy Medical Vision-Language Models.

A framework for causally grounded medical diagnosis built on Qwen2.5-VL-32B.
"""

__version__ = "0.1.0"

from .models import MedCausalX, CausalTokenizer, QwenVLWrapper
from .datasets import CRMedDataset, CRMedCollator
from .training import (
    CausalSFTTrainer,
    ErrorAttributedDPOTrainer,
    CausalGRPOTrainer,
    CausalRewardFunctions
)
from .utils import ComprehensiveEvaluator

__all__ = [
    "MedCausalX",
    "CausalTokenizer",
    "QwenVLWrapper",
    "CRMedDataset",
    "CRMedCollator",
    "CausalSFTTrainer",
    "ErrorAttributedDPOTrainer",
    "CausalGRPOTrainer",
    "CausalRewardFunctions",
    "ComprehensiveEvaluator",
]