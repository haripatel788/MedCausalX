import json
import unittest
from pathlib import Path
from research.structural_evidence import load_evidence, validate_report

FIXTURE = Path(__file__).resolve().parents[1] / 'examples' / 'synthetic_damage.json'

class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.report = json.loads(FIXTURE.read_text())
    def test_load(self):
        self.assertEqual(load_evidence(FIXTURE)['damage']['crack_pixels'], 5)
    def test_unknown_context(self):
        self.assertEqual(len(validate_report(self.report)['missing_context']), 4)
    def test_area(self):
        self.report['damage']['crack_area_percent'] = 90
        with self.assertRaises(ValueError): validate_report(self.report)
    def test_bbox(self):
        self.report['damage']['bounding_box']['width_px'] = 6
        with self.assertRaises(ValueError): validate_report(self.report)
    def test_flag(self):
        self.report['damage']['crack_detected'] = False
        with self.assertRaises(ValueError): validate_report(self.report)
    def test_angle(self):
        self.report['damage']['dominant_orientation_deg'] = 180
        with self.assertRaises(ValueError): validate_report(self.report)
    def test_empty(self):
        self.report['damage'].update(crack_pixels=0, crack_detected=False, crack_area_percent=0, connected_regions_8=0, bounding_box=None, dominant_orientation_deg=None)
        self.assertFalse(validate_report(self.report)['damage']['crack_detected'])
    def test_scale(self):
        self.report['physical_scale_mm_per_pixel'] = -1
        with self.assertRaises(ValueError): validate_report(self.report)
    def test_nde_measurements(self):
        self.report['nde_measurements'] = {'half_cell_potential_mv': -380, 'delamination_detected': True}
        self.assertEqual(validate_report(self.report)['nde_measurements']['half_cell_potential_mv'], -380)
        self.report['nde_measurements'] = {'bad': float('nan')}
        with self.assertRaises(ValueError): validate_report(self.report)
        self.report['nde_measurements'] = ['not', 'a', 'dict']
        with self.assertRaises(ValueError): validate_report(self.report)
