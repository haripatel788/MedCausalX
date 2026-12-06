"""Validate MixerCSeg reports without importing any AI dependencies."""
import json
import math
from pathlib import Path

CONTEXT = ('physical_scale_mm_per_pixel', 'loading_conditions',
           'material_properties', 'inspection_history')


def validate_report(report):
    if not isinstance(report, dict):
        raise ValueError('Expected a JSON object')
    def require(condition, message):
        if not condition:
            raise ValueError(message)
    def integer(value):
        return type(value) is int
    def number(value):
        return type(value) in (int, float) and math.isfinite(value)
    require(isinstance(report.get('image_id'), str) and bool(report['image_id'].strip()), 'Missing image_id')
    require(report.get('score_representation') == 'per_image_max_scaled_uint8', 'Unsupported score representation')
    d = report.get('damage')
    require(isinstance(d, dict), 'Missing damage object')
    w, h = d.get('mask_width_px'), d.get('mask_height_px')
    require(integer(w) and integer(h) and w > 0 and h > 0, 'Invalid mask dimensions')
    n, regions = d.get('crack_pixels'), d.get('connected_regions_8')
    require(integer(n) and 0 <= n <= w*h, 'Invalid crack pixel count')
    require(integer(regions) and (1 <= regions <= n if n else regions == 0), 'Invalid region count')
    require(type(d.get('crack_detected')) is bool and d['crack_detected'] == bool(n), 'Inconsistent detection flag')
    t, area = d.get('threshold'), d.get('crack_area_percent')
    require(number(t) and 0 < t <= 1, 'Invalid threshold')
    require(number(area) and 0 <= area <= 100 and abs(area - 100*n/(w*h)) <= 0.000001, 'Inconsistent area percentage')
    box, angle = d.get('bounding_box'), d.get('dominant_orientation_deg')
    require('bounding_box' in d and 'dominant_orientation_deg' in d, 'Missing geometry fields')
    if n:
        require(isinstance(box, dict), 'Missing bounding box')
        x,y,bw,bh = (box.get(k) for k in ('x','y','width_px','height_px'))
        require(all(integer(v) for v in (x,y,bw,bh)) and x>=0 and y>=0 and bw>0 and bh>0 and x+bw<=w and y+bh<=h and n<=bw*bh, 'Invalid bounding box')
    else:
        require(box is None, 'Empty mask must have no bounding box')
    require(angle is None or (n>=2 and number(angle) and 0<=angle<180), 'Invalid orientation')
    context = {key: report.get(key) for key in CONTEXT}
    scale = context['physical_scale_mm_per_pixel']
    require(scale is None or (number(scale) and scale>0), 'Invalid physical scale')
    nde = report.get('nde_measurements')
    if nde is not None:
        require(isinstance(nde, dict), 'nde_measurements must be an object or null')
        for k, v in nde.items():
            require(isinstance(k, str) and bool(k.strip()), 'Invalid NDE measurement key')
            if type(v) in (int, float):
                require(math.isfinite(v), f'Non-finite NDE value for {k}')
            elif type(v) is not bool and not isinstance(v, str):
                raise ValueError(f'Unsupported NDE value type for {k}')
    return {'image_id': report['image_id'], 'score_representation': report['score_representation'],
            'damage': dict(d), 'engineering_context': context,
            'nde_measurements': dict(nde) if nde is not None else None,
            'missing_context': [key for key,value in context.items() if value is None],
            'limitations': ['Segmentation predictions are not verified observations.',
                            'Per-image normalized scores are not calibrated probabilities.',
                            'Pixel geometry alone cannot establish physical cause or structural safety.']}


def load_evidence(path):
    with Path(path).open(encoding='utf-8') as stream:
        return validate_report(json.load(stream))
