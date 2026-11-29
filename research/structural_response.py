"""Strict JSON response validation; does not establish engineering correctness."""
import json

FIELDS = {'localization', 'characterization', 'hypotheses', 'verification', 'conclusion'}
HYPOTHESIS_FIELDS = {'mechanism', 'supporting_evidence', 'conflicting_evidence', 'required_evidence'}


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'Duplicate JSON key: {key}')
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f'Invalid JSON constant: {value}')


def _check_object(value, fields, label):
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError(f'{label} must contain exactly {sorted(fields)}')


def _check_text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{label} must be nonempty text')


def parse_response(raw):
    """Return a schema-valid object or raise ValueError; never repair model output."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError('Response must be nonempty text')
    try:
        result = json.loads(raw, object_pairs_hook=_unique_object,
                            parse_constant=_reject_constant)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError('Response must be one valid JSON object') from exc
    _check_object(result, FIELDS, 'Response')
    for key in FIELDS - {'hypotheses'}:
        _check_text(result[key], key)
    if not isinstance(result['hypotheses'], list):
        raise ValueError('hypotheses must be an array')
    for index, hypothesis in enumerate(result['hypotheses']):
        _check_object(hypothesis, HYPOTHESIS_FIELDS, f'hypothesis {index}')
        for key in HYPOTHESIS_FIELDS:
            _check_text(hypothesis[key], f'hypothesis {index}.{key}')
    return result
