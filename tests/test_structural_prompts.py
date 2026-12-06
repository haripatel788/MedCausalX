import copy
import json
from pathlib import Path
import unittest
from research.structural_prompts import build_prompt, DEFAULT_QUERY


class PromptTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / 'examples' / 'synthetic_damage.json'
        self.report = json.loads(path.read_text())

    def payload(self, prompt):
        return json.loads(prompt.split('INPUT JSON:\n', 1)[1])

    def test_default_query(self):
        self.assertEqual(self.payload(build_prompt(self.report))['query'], DEFAULT_QUERY)

    def test_custom_query(self):
        self.assertEqual(self.payload(build_prompt(self.report, 'Inspect beam'))['query'], 'Inspect beam')

    def test_geometry(self):
        self.assertEqual(self.payload(build_prompt(self.report))['evidence']['damage'], self.report['damage'])

    def test_unknown_context(self):
        e = self.payload(build_prompt(self.report))['evidence']
        self.assertIsNone(e['engineering_context']['loading_conditions'])
        self.assertIn('loading_conditions', e['missing_context'])

    def test_output_contract(self):
        p = build_prompt(self.report)
        for key in ('localization:', 'characterization:', 'hypotheses:', 'verification:', 'conclusion:'):
            self.assertIn(key, p)

    def test_uncertainty(self):
        p = build_prompt(self.report)
        self.assertIn('not calibrated probabilities', p)
        self.assertIn('Do not establish causation', p)

    def test_invalid_report(self):
        self.report['damage']['crack_pixels'] = -1
        with self.assertRaises(ValueError):
            build_prompt(self.report)

    def test_invalid_query(self):
        with self.assertRaises(ValueError):
            build_prompt(self.report, ' ')

    def test_no_mutation(self):
        original = copy.deepcopy(self.report)
        build_prompt(self.report)
        self.assertEqual(self.report, original)

    def test_ablation_modes(self):
        p_only = self.payload(build_prompt(self.report, ablation='prompt_only'))
        self.assertNotIn('damage', p_only['evidence'])
        img_only = self.payload(build_prompt(self.report, ablation='image_only'))
        self.assertNotIn('evidence', img_only)
        with self.assertRaises(ValueError):
            build_prompt(self.report, ablation='invalid')
