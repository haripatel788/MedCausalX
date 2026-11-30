# Structural causal reasoning with MedCausalX

Research prototype | structural-research branch | November 2026

## Objective
Adapt medical vision-language reasoning to structural condition assessment using images and quantitative crack segmentation evidence from MixerCSeg. The present prototype addresses damage characterization and mechanism hypotheses, not validated causal identification, prognosis, or safety certification.

## Architecture
1. MixerCSeg generates crack masks and JSON damage reports (pixel coverage, connected regions, bounding box and dominant image orientation).
2. `research/structural_evidence.py` validates reports and preserves unknown engineering context.
3. `research/structural_prompts.py` builds structural localization, damage characterization, mechanism hypothesis and verification (S-D-M-V) prompts.
4. `research/checkpoint_loader.py` explicitly selects a base Qwen2.5-VL model or a compatible local LoRA adapter.
5. `research/structural_inference.py` combines image and prompt, uses greedy generation and decodes only newly generated tokens.
6. `research/structural_response.py` validates the JSON response without repairing malformed outputs.
7. `research/evaluation.py` counts generated, valid, invalid and runtime-failed responses.
8. `scripts/run_structural.py` and `run_structural.sh` orchestrate experiments.

The original medical implementation is retained as a reference. This is a prompt and evidence integration prototype, not a newly trained model.

## Verification status
At commit `c5ca234`, the developer's Mac passed 44 unit tests (8 evidence, 9 prompt, 9 response, 4 inference, 5 checkpoint configuration, 5 evaluation, 4 pipeline integration). Bash syntax and Python CLI help also passed. MixerCSeg separately passed eight damage-analysis unit tests. Generation is mocked in CPU tests; no real model inference, trained checkpoint loading or GPU benchmark has been verified.

## Execution
From the repository root, run CPU tests:

```bash
python3 -B -m unittest discover -s tests -v
bash -n run_structural.sh
python3 -B -m scripts.run_structural --help
```

Prepare a JSON manifest containing image/report pairs. Paths are relative to the manifest directory or absolute. Each image basename must match the report's `image_id`; identifiers must be unique. Example (illustrative paths):

```json
[
  {"image": "images/crack001.png", "report": "reports/crack001.json"}
]
```

Validate the first five cases without loading a model:

```bash
bash run_structural.sh --mode base --manifest /data/manifest.json --output results/smoke_test --limit 5 --dry-run
```

On the lab GPU only, after confirming environment, memory and dataset availability:

```bash
bash run_structural.sh --mode base --manifest /data/manifest.json --output results/smoke_test --limit 5
```

Default base: `Qwen/Qwen2.5-VL-32B-Instruct`. BF16 weights alone require roughly 64 GB (decimal), before runtime overhead. Confirm available hardware; a smaller compatible Qwen2.5-VL model can be selected with `--model-name` and must be reported as a different baseline. No automatic fallback is intended.

For compatible local trained LoRA weights, use `--mode adapter --checkpoint /path/to/adapter` instead of `--mode base`. The loader requires adapter_config.json, nonempty adapter_model.safetensors and tokenizer_config.json, and rejects unsupported vocabulary expansion. Original trained MedCausalX checkpoint availability and compatibility are unresolved.

The output directory must not already exist. Outputs: provenance.json, results.jsonl, summary.json. Dry run checks selected manifest entries and checkpoint configuration, not image decoding or model execution. A model-loading failure can leave an incomplete output directory; use a fresh directory for a subsequent run.

## Evaluation plan
Use published segmentation and medical reasoning results as literature references, not as measured structural performance. Record dataset, split, checkpoint, preprocessing, metric definition and source for each published number. Begin with the original MixerCSeg dataset and matching checkpoint, then evaluate the target structural dataset separately.

Proposed ablations on identical held-out structural cases: A image-only base VLM; B image plus structural prompt; C image plus structural prompt and predicted damage metrics; D compatible trained adapter plus the same inputs as C. A and B require additional runner/prompt variants; C is the current base-mode path, D is conditional. Keep generation settings fixed. Record model revision, dependency versions, GPU, dataset version and commit for each experiment (some require manual recording beyond current provenance).

Implemented metrics: schema-valid rate = valid/generated; end-to-end valid rate = valid/attempted. Runtime failures are counted separately. Undefined rates are null. These are reliability metrics, not scientific accuracy.

Future expert evaluation: damage characterization correctness, mechanism plausibility, evidence grounding, unsupported claims and appropriate abstention. Use expert annotations, a predefined rubric and independent review. Segmentation evaluation should use ground-truth masks and appropriate overlap metrics. Prognosis requires longitudinal observations and separate validation.

## Limitations and next steps
- Per-image max-scaled scores are not calibrated probabilities; weak predictions may be amplified. Validate thresholds and segmentation quality.
- Pixel orientation is not structural-axis orientation; coverage is not physical crack width. Unknown loads, material, scale and inspection history must remain unknown.
- Geometry alone cannot establish causal mechanisms. S-D-M-V is a proposed reasoning framework, not a validated structural causal model.
- Schema validity does not establish scientific correctness.
- Confirm checkpoint availability, licensing (upstream license status unclear), lab dependencies and hardware before execution or redistribution.
- Run a real manifest dry run, then a small GPU smoke test, resolve runtime issues, and only then expand experiments. No model results are claimed yet.

## Repositories
- https://github.com/haripatel788/MedCausalX/tree/structural-research
- https://github.com/haripatel788/MixerCSeg/tree/structural-research
- Upstream: https://github.com/zhcz328/MedCausalX and https://github.com/spiderforest/MixerCSeg
