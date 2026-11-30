import json
import unittest
from research.evaluation import summarize_results

VALID = json.dumps(dict(localization='Unknown', characterization='Predicted crack', hypotheses=[], verification='Missing context', conclusion='Uncertain'))

class EvaluationTests(unittest.TestCase):
    def test_mixed(self):
        r = summarize_results([dict(image_id='a', raw_response=VALID), dict(image_id='b', raw_response='bad'), dict(image_id='c', runtime_error='OOM')])
        self.assertEqual(r['schema_valid_rate'], .5)
        self.assertEqual(r['end_to_end_valid_rate'], 1/3)
        self.assertEqual(r['runtime_failed'], 1)
    def test_empty(self):
        self.assertIsNone(summarize_results([])['end_to_end_valid_rate'])
    def test_failure_only(self):
        self.assertIsNone(summarize_results([dict(image_id='a', runtime_error='OOM')])['schema_valid_rate'])
    def test_duplicate(self):
        with self.assertRaises(ValueError):
            summarize_results([dict(image_id='a'), dict(image_id='a')])
    def test_revalidate(self):
        self.assertEqual(summarize_results([dict(image_id='a', raw_response='bad', schema_valid=True)])['invalid'], 1)
