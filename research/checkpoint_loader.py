"""Explicit baseline or local PEFT checkpoint loading for structural inference."""
import json
from pathlib import Path
from types import SimpleNamespace

DEFAULT_MODEL = 'Qwen/Qwen2.5-VL-32B-Instruct'


def checkpoint_plan(mode, checkpoint=None, model_name=None):
    if mode == 'base':
        if checkpoint is not None:
            raise ValueError('Base mode must not receive a checkpoint')
        return {'mode': mode, 'model_name': model_name or DEFAULT_MODEL, 'checkpoint': None}
    if mode != 'adapter' or checkpoint is None:
        raise ValueError('Choose base or adapter mode with a local checkpoint')
    path = Path(checkpoint).resolve()
    config = path / 'adapter_config.json'
    weights = path / 'adapter_model.safetensors'
    if not config.is_file() or not weights.is_file() or not weights.stat().st_size:
        raise ValueError('Expected adapter_config.json and nonempty adapter_model.safetensors')
    data = json.loads(config.read_text(encoding='utf-8'))
    if not isinstance(data, dict) or data.get('peft_type') != 'LORA':
        raise ValueError('Expected a LoRA adapter configuration')
    base = data.get('base_model_name_or_path')
    if not isinstance(base, str) or not base.strip() or (model_name and model_name != base):
        raise ValueError('Missing or incompatible base model identity')
    if not (path / 'tokenizer_config.json').is_file():
        raise ValueError('Adapter must include its saved tokenizer/processor')
    return {'mode': mode, 'model_name': base, 'checkpoint': str(path)}


def load_structural_model(mode, checkpoint=None, model_name=None):
    """GPU-only loader; never silently fall back to the base model."""
    plan = checkpoint_plan(mode, checkpoint, model_name)
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for this research loader')
    processor = AutoProcessor.from_pretrained(plan['checkpoint'] or plan['model_name'])
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        plan['model_name'], torch_dtype=torch.bfloat16, device_map='auto')
    if mode == 'adapter':
        from peft import PeftModel
        # Added tokens require saved embedding weights, not random initialization.
        if len(processor.tokenizer) > model.get_input_embeddings().num_embeddings:
            raise ValueError('Expanded vocabulary requires verified embedding restoration; unsupported checkpoint')
        model = PeftModel.from_pretrained(model, plan['checkpoint'], is_trainable=False)
    model.eval()
    return SimpleNamespace(model=model, processor=processor, eval=model.eval, provenance=plan)
