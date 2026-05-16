# MedCausalX Architecture

## System Overview

MedCausalX implements causally grounded medical reasoning through three core components:

### 1. Causal Factorization Framework
- **Structural Causal Model (SCM)**: A→P→Y hierarchy
- **Anatomical Localization (A)**: Spatial grounding with bounding boxes
- **Pathological Characterization (P)**: Disease manifestation analysis
- **Diagnostic Conclusion (Y)**: Final clinical assessment

### 2. Adaptive Reflection Mechanism
- **Reflective Tokens**: `<CAUSAL>` triggers causal analysis, `<VERIFY>` enables correction
- **Dynamic Reasoning**: Model autonomously determines when verification is needed
- **Error Detection**: Semantic similarity thresholding (τ=0.7) identifies failure points

### 3. Dual-Policy Optimization
- **Off-Policy DPO**: Leverages error trajectories for stable refinement
- **On-Policy GRPO**: Adaptive exploration with group-relative advantages
- **Trajectory-Level Rewards**: Balances accuracy, format validity, and causal consistency

## Model Architecture

```
Qwen2.5-VL-32B Base
├── Vision Encoder
│   ├── Image Preprocessing
│   └── Feature Extraction
├── LoRA Adaptation (r=64, α=128)
│   ├── Query Projection
│   ├── Key Projection
│   └── Value Projection
└── Causal Decoder
    ├── Reflective Token Processing
    ├── Causal Chain Generation
    └── Verification Logic
```

## Training Pipeline

### Stage I: Causal SFT (3 epochs)
- **Dataset**: CRMed with unified sequence structure
- **Objective**: Maximize likelihood over (L, C, y) trajectories
- **Optimizer**: AdamW (lr=1e-6, wd=5e-5)
- **Scheduler**: Linear warmup (500 steps) + cosine annealing

### Stage II-A: Off-Policy DPO (2 epochs)
- **Error Localization**: Semantic divergence detection
- **Preference Pairs**: Contrast erroneous vs correct continuations
- **KL Coefficient**: β=0.1
- **Advantage**: Leverages pre-collected failures without online sampling

### Stage II-B: On-Policy GRPO (2000 steps)
- **Group Size**: G=8 trajectories per input
- **Advantage Normalization**: A^(g) = (R^(g) - R̄) / (σ_R + ε)
- **Stability Constant**: ε=1e-8
- **Entropy Regularization**: Prevents mode collapse

## CRMed Dataset Structure

### Annotation Layers
1. **Spatial Grounding**: Bounding boxes (IoU>0.7)
2. **Causal Chains**: Structured A→P→Y decomposition
3. **Counterfactual Variants**:
   - D_shortcut: Perturbed anatomy (±50px shifts, ×[0.8,1.2] scale)
   - D_partial: Misaligned pathology under same localization

### Data Format
```python
{
    "image": PIL.Image,
    "query": str,
    "causal_token": "<CAUSAL>",
    "reasoning_biased": str,  # From D_shortcut or D_partial
    "verify_token": "<VERIFY>",
    "reasoning_gold": str,    # From D_causal
    "answer": str
}
```

## Inference Protocol

1. **Input Processing**: Image + query encoding
2. **Mode Selection**: Model samples `<CAUSAL>` or direct response
3. **Preliminary Reasoning**: Generate R^(1) with anatomical/pathological analysis
4. **Verification Check**: Model decides `<VERIFY>` or `<ACCEPT>`
5. **Refinement**: If verified, produce R^(2) with corrected reasoning
6. **Answer Extraction**: Final diagnostic conclusion

## Implementation Details

### Dependencies
- transformers >= 4.45.0
- trl >= 0.22.0
- torch >= 2.0.0
- flash-attn >= 2.3.0
- peft >= 0.11.0

### Hardware Requirements
- **Training**: 6× NVIDIA A100 (40GB)
- **Inference**: 1× A100 (40GB) or 2× RTX 4090
- **Memory**: Gradient accumulation for effective batch size of 24

### Distributed Training
- **Framework**: DeepSpeed ZeRO-3
- **Communication**: NCCL backend
- **Gradient Checkpointing**: Enabled
- **Mixed Precision**: bfloat16

## Performance Characteristics

### Computational Efficiency
- **Parameters**: 32B (trainable: 2.1B via LoRA)
- **FLOPs**: ~150 TFLOPs per sample
- **Training Time**: ~72 hours per dataset (5-fold CV)
- **Inference**: ~8 samples/sec on A100

### Scaling Properties
- **3B → 14B**: +20% accuracy, +18% consistency
- **14B → 32B**: +6% accuracy, +7% consistency
- **Diminishing returns beyond 32B observed**

## Extension Guidelines

### Adding New Datasets
1. Implement dataset class in `datasets/custom_dataset.py`
2. Add causal annotation pipeline
3. Register in `prepare_crmed_dataset.py`

### Custom Reward Functions
1. Inherit from `CausalRewardFunctions` in `training/rewards.py`
2. Implement task-specific metrics
3. Pass to trainer via `reward_funcs` parameter

### Fine-tuning for New Domains
1. Prepare domain-specific CRMed subset
2. Adjust hyperparameters in configs
3. Run abbreviated training (1 epoch SFT + GRPO)

## References

- Qwen2.5-VL: https://github.com/QwenLM/Qwen-VL
- TRL Library: https://github.com/huggingface/trl
- DeepSpeed: https://github.com/microsoft/DeepSpeed