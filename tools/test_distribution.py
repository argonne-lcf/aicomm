"""Run directly outside the checkout to validate an installed distribution."""
import importlib.metadata
import importlib.resources
import subprocess
import sys
import unittest
from pathlib import Path

class InstalledDistributionTests(unittest.TestCase):
    def test_metadata_and_resources(self):
        import aicomm
        self.assertEqual(importlib.metadata.version('aicomm-benchmark'), aicomm.__version__)
        self.assertIn('site-packages', aicomm.__file__)
        root = Path(aicomm.__file__).parent
        self.assertTrue((root/'transfer/pci_fixed_cuda.cu').is_file())
        self.assertTrue(importlib.resources.files('aicomm.config').joinpath('config.yaml').is_file())

    def test_entrypoints(self):
        for name in ['aicomm', 'dl_comm', 'dl_comm.dl_comm_main']:
            result = subprocess.run([sys.executable, '-m', name, '--cfg', 'job'], text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('framework: pytorch', result.stdout)

    def test_legacy_resources(self):
        import dl_comm.config
        import aicomm.config
        self.assertEqual(aicomm.config.__spec__.name, 'aicomm.config')
        self.assertTrue(importlib.resources.files('aicomm.config').joinpath('config_spec.json').is_file())

if __name__ == '__main__':
    unittest.main()
