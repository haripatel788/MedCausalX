"""Structural inference adapter for an already loaded MedCausalX model."""
from .structural_prompts import build_prompt, DEFAULT_QUERY
from .structural_response import parse_response


def run_structural_inference(model, image, report, query=DEFAULT_QUERY, max_new_tokens=2048, ablation='metrics_and_prompt'):
    """Generate and validate a response; preserve invalid raw outputs for evaluation."""
    prompt = build_prompt(report, query, ablation=ablation)
    if type(max_new_tokens) is not int or max_new_tokens <= 0:
        raise ValueError('max_new_tokens must be a positive integer')
    if image is None:
        raise ValueError('An image is required')
    raw = generate_text(model, image, prompt, max_new_tokens)
    result = {'image_id': report['image_id'], 'raw_response': raw,
              'schema_valid': False, 'response': None, 'validation_error': None}
    try:
        result['response'] = parse_response(raw)
        result['schema_valid'] = True
    except ValueError as exc:
        result['validation_error'] = str(exc)
    return result


def generate_text(model, image, prompt, max_new_tokens):
    """Bypass medical prompt/parser; decode only newly generated tokens."""
    import torch
    from PIL import Image
    from os import PathLike
    if isinstance(image, (str, PathLike)):
        with Image.open(image) as source:
            image = source.convert('RGB')
    messages = [{'role': 'user', 'content': [
        {'type': 'image', 'image': image}, {'type': 'text', 'text': prompt}]}]
    processor = model.processor
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors='pt', padding=True).to(model.model.device)
    model.eval()
    with torch.inference_mode():
        output = model.model.generate(**inputs, max_new_tokens=max_new_tokens,
                                      do_sample=False, num_beams=1)
    return processor.batch_decode(output[:, inputs['input_ids'].shape[1]:],
                                  skip_special_tokens=True,
                                  clean_up_tokenization_spaces=False)[0]
