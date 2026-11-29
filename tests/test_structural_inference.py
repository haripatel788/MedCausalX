import json
import unittest
from pathlib import Path
from unittest.mock import patch
from research.structural_inference import run_structural_inference

REPORT = json.loads((Path(__file__).resolve().parents[1] / 'examples/synthetic_damage.json').read_text())
VALID = json.dumps(dict(localization='Unknown', characterization='Predicted crack', hypotheses=[], verification='Missing context', conclusion='Uncertain'))

class InferenceTests(unittest.TestCase):
    @patch('research.structural_inference.generate_text', return_value=VALID)
    def test_valid(self, generate):
        result = run_structural_inference(None, 'image.png', REPORT)
        self.assertTrue(result['schema_valid'])
        self.assertEqual(result['raw_response'], VALID)
        self.assertIn('INPUT JSON', generate.call_args.args[2])
        self.assertEqual(result['image_id'], REPORT['image_id'])

    @patch('research.structural_inference.generate_text', return_value='invalid')
    def test_invalid_response(self, generate):
        result = run_structural_inference(None, 'image.png', REPORT)
        self.assertFalse(result['schema_valid'])
        self.assertEqual(result['raw_response'], 'invalid')
        self.assertIsNone(result['response'])
        self.assertTrue(result['validation_error'])

    @patch('research.structural_inference.generate_text')
    def test_invalid_input(self, generate):
        for report, image, tokens in [({}, 'image.png', 10), (REPORT, None, 10), (REPORT, 'image.png', 0)]:
            with self.assertRaises(ValueError):
                run_structural_inference(None, image, report, max_new_tokens=tokens)
        generate.assert_not_called()

    @patch('research.structural_inference.generate_text', side_effect=RuntimeError('GPU failure'))
    def test_runtime_failure(self, generate):
        with self.assertRaises(RuntimeError):
            run_structural_inference(None, 'image.png', REPORT)
