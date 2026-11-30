"""CPU integration tests; generation is simulated, not model inference."""
import json
import unittest
from pathlib import Path
from unittest.mock import patch
from research.structural_inference import run_structural_inference
from research.evaluation import summarize_results

VALID = json.dumps(dict(localization='Unknown', characterization='Predicted diagonal crack', hypotheses=[], verification='Missing loading history', conclusion='Cause uncertain'))

class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.report = json.loads((Path(__file__).resolve().parents[1] / 'examples/synthetic_damage.json').read_text())

    @patch('research.structural_inference.generate_text', return_value=VALID)
    def test_valid_pipeline(self, generate):
        result = run_structural_inference(None, 'synthetic.png', self.report)
        prompt = generate.call_args.args[2]
        self.assertIn('45.0', prompt)
        self.assertIn('loading_conditions', prompt)
        self.assertTrue(result['schema_valid'])
        self.assertEqual(summarize_results([result])['end_to_end_valid_rate'], 1)

    @patch('research.structural_inference.generate_text', return_value='not JSON')
    def test_invalid_pipeline(self, generate):
        result = run_structural_inference(None, 'synthetic.png', self.report)
        self.assertEqual(result['raw_response'], 'not JSON')
        self.assertFalse(result['schema_valid'])
        self.assertEqual(summarize_results([result])['invalid'], 1)

    @patch('research.structural_inference.generate_text')
    def test_invalid_evidence_stops_generation(self, generate):
        self.report['damage']['crack_pixels'] = 100
        with self.assertRaises(ValueError):
            run_structural_inference(None, 'synthetic.png', self.report)
        generate.assert_not_called()

    @patch('research.structural_inference.generate_text', side_effect=RuntimeError('simulated failure'))
    def test_runtime_failure_accounting(self, generate):
        try:
            run_structural_inference(None, 'synthetic.png', self.report)
        except RuntimeError as exc:
            record = dict(image_id=self.report['image_id'], runtime_error=str(exc))
        else:
            self.fail('Expected simulated failure')
        metrics = summarize_results([record])
        self.assertEqual(metrics['runtime_failed'], 1)
        self.assertEqual(metrics['generated'], 0)
        self.assertIsNone(metrics['schema_valid_rate'])
