import json
import unittest
from research.structural_response import parse_response


class ResponseTests(unittest.TestCase):
    def setUp(self):
        self.response = dict(localization='Unknown component', characterization='Predicted crack',
                             hypotheses=[dict(mechanism='Possible shear', supporting_evidence='Diagonal geometry',
                                              conflicting_evidence='Unknown', required_evidence='Loading history')],
                             verification='Alternatives remain', conclusion='Cause uncertain')

    def check_invalid(self):
        with self.assertRaises(ValueError):
            parse_response(json.dumps(self.response))

    def test_valid(self):
        self.assertEqual(parse_response(json.dumps(self.response)), self.response)

    def test_empty_hypotheses(self):
        self.response['hypotheses'] = []
        self.assertEqual(parse_response(json.dumps(self.response)), self.response)

    def test_missing(self):
        del self.response['verification']
        self.check_invalid()

    def test_extra(self):
        self.response['confidence'] = 0.99
        self.check_invalid()

    def test_blank(self):
        self.response['conclusion'] = '  '
        self.check_invalid()

    def test_wrong_type(self):
        self.response['hypotheses'] = {}
        self.check_invalid()

    def test_nested_missing(self):
        del self.response['hypotheses'][0]['required_evidence']
        self.check_invalid()

    def test_nested_type(self):
        self.response['hypotheses'][0]['mechanism'] = None
        self.check_invalid()

    def test_malformed(self):
        for raw in ('{', '[]', '', None, '```json\n{}\n```', '{} {}', '{"x":NaN}', '{"x":1,"x":2}'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_response(raw)
