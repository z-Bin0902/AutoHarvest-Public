"""Deployment-only checks; no model loading or sensor access."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

MODULE_PATH = Path(__file__).parents[1] / 'autohar_segformer/deployment.py'
SPEC = importlib.util.spec_from_file_location('deployment', MODULE_PATH)
DEPLOYMENT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DEPLOYMENT)


class DeploymentTests(unittest.TestCase):
    def test_defaults_follow_selected_workspace(self):
        model, python = DEPLOYMENT.default_paths('/tmp/workspace with spaces', {})
        self.assertEqual(model, Path('/tmp/workspace with spaces/data/analysis/all_labels_training_20261008/checkpoint'))
        self.assertEqual(python, Path('/tmp/workspace with spaces/data_o/runtime/segformer/bin/python'))

    def test_explicit_environment_overrides_survive(self):
        model, python = DEPLOYMENT.default_paths('/unused', {
            'AUTOHAR_SEGFORMER_MODEL': '/tmp/historical-model',
            'AUTOHAR_SEGFORMER_PYTHON': '/tmp/custom-python',
        })
        self.assertEqual(model, Path('/tmp/historical-model'))
        self.assertEqual(python, Path('/tmp/custom-python'))

    def test_missing_model_does_not_select_another_checkpoint(self):
        with tempfile.TemporaryDirectory() as root, patch.dict('os.environ', {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, 'missing local model file'):
                DEPLOYMENT.check_assets(root)


if __name__ == '__main__':
    unittest.main()
