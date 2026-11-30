"""Evaluate response-format compliance, not scientific correctness."""
from .structural_response import parse_response


def summarize_results(results):
    """One record per attempted image; runtime failures have runtime_error text."""
    seen = set()
    counts = dict(attempted=0, valid=0, invalid=0, runtime_failed=0)
    for record in results:
        image_id = record['image_id']
        if not isinstance(image_id, str) or not image_id.strip() or image_id in seen:
            raise ValueError('Missing or duplicate image_id')
        seen.add(image_id)
        counts['attempted'] += 1
        if record.get('runtime_error'):
            counts['runtime_failed'] += 1
            continue
        try:
            parse_response(record.get('raw_response'))
        except ValueError:
            counts['invalid'] += 1
        else:
            counts['valid'] += 1
    generated = counts['valid'] + counts['invalid']
    counts['generated'] = generated
    counts['schema_valid_rate'] = counts['valid'] / generated if generated else None
    counts['end_to_end_valid_rate'] = counts['valid'] / counts['attempted'] if counts['attempted'] else None
    return counts
