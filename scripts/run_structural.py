"""GPU experiment runner. Run from repository root with python -m scripts.run_structural."""
import argparse
import json
from pathlib import Path
from research.checkpoint_loader import checkpoint_plan, load_structural_model
from research.structural_evidence import validate_report
from research.structural_prompts import ABLATION_MODES
from research.structural_inference import run_structural_inference
from research.evaluation import summarize_results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--mode', choices=['base', 'adapter'], required=True)
    p.add_argument('--checkpoint')
    p.add_argument('--model-name')
    p.add_argument('--limit', type=int, default=5)
    p.add_argument('--max-new-tokens', type=int, default=2048)
    p.add_argument('--ablation', choices=ABLATION_MODES, default='metrics_and_prompt')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    if a.limit < 1 or a.max_new_tokens < 1:
        p.error('limit and max-new-tokens must be positive')
    plan = checkpoint_plan(a.mode, a.checkpoint, a.model_name)
    rows = json.loads(a.manifest.read_text())
    if not isinstance(rows, list) or not rows:
        p.error('manifest must be a nonempty JSON array')
    cases, seen = [], set()
    for row in rows[:a.limit]:
        image = a.manifest.parent / row['image']
        report = json.loads((a.manifest.parent / row['report']).read_text())
        validate_report(report)
        if not image.is_file() or report['image_id'] not in (image.name, image.stem) or report['image_id'] in seen:
            p.error('missing image, image ID mismatch or duplicate image ID')
        seen.add(report['image_id'])
        cases.append((image, report))
    if a.dry_run:
        print(json.dumps({'plan': plan, 'cases': len(cases)}, indent=2))
        return
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output / 'provenance.json').write_text(json.dumps(dict(plan, manifest=str(a.manifest.resolve()), limit=a.limit, max_new_tokens=a.max_new_tokens, ablation=a.ablation), indent=2))
    model = load_structural_model(a.mode, a.checkpoint, a.model_name)
    records = []
    with (a.output / 'results.jsonl').open('x') as stream:
        for image, report in cases:
            try:
                record = run_structural_inference(model, image, report, max_new_tokens=a.max_new_tokens, ablation=a.ablation)
            except Exception as exc:
                record = {'image_id': report['image_id'], 'runtime_error': f'{type(exc).__name__}: {exc}'}
            records.append(record)
            stream.write(json.dumps(record, allow_nan=False) + '\n')
            stream.flush()
    summary = summarize_results(records)
    (a.output / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    if summary['runtime_failed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
