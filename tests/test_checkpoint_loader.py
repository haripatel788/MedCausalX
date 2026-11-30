import json
import tempfile
import unittest
from pathlib import Path
from research.checkpoint_loader import checkpoint_plan, DEFAULT_MODEL


class CheckpointTests(unittest.TestCase):
    def test_base(self):
        self.assertEqual(checkpoint_plan('base')['model_name'], DEFAULT_MODEL)
    def test_base_rejects_checkpoint(self):
        with self.assertRaises(ValueError):
            checkpoint_plan('base', 'anything')
    def test_missing(self):
        with self.assertRaises(ValueError):
            checkpoint_plan('adapter')
    def test_unknown_mode(self):
        with self.assertRaises(ValueError):
            checkpoint_plan('other')
    def test_adapter(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            (p/'adapter_config.json').write_text(json.dumps({'peft_type':'LORA','base_model_name_or_path':DEFAULT_MODEL}))
            (p/'adapter_model.safetensors').write_bytes(b'placeholder')
            (p/'tokenizer_config.json').write_text('{}')
            self.assertEqual(checkpoint_plan('adapter', p)['checkpoint'], str(p.resolve()))
            with self.assertRaises(ValueError):
                checkpoint_plan('adapter', p, 'wrong-model')
            (p/'adapter_model.safetensors').unlink()
            with self.assertRaises(ValueError):
                checkpoint_plan('adapter', p)
