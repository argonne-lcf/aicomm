"""Run directly outside the checkout to validate an installed distribution."""
import importlib.metadata
import importlib.resources
import subprocess
import sys
import unittest
from pathlib import Path

class InstalledDistributionTests(unittest.TestCase):
    def test_metadata_and_resources(self):
        import aicomm_benchmark
        self.assertEqual(importlib.metadata.version('aicomm-benchmark'), aicomm_benchmark.__version__)
        self.assertIn('site-packages', aicomm_benchmark.__file__)
        root = Path(aicomm_benchmark.__file__).parent
        self.assertTrue((root/'transfer/pci_fixed_cuda.cu').is_file())
        self.assertTrue(importlib.resources.files('aicomm_benchmark.config').joinpath('config.yaml').is_file())

    def test_entrypoints(self):
        for name in ['aicomm_benchmark', 'aicomm', 'dl_comm', 'dl_comm.dl_comm_main']:
            result = subprocess.run([sys.executable, '-m', name, '--cfg', 'job'], text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('framework: pytorch', result.stdout)

    def test_aicomm_alias(self):
        import aicomm.config as old
        import aicomm_benchmark.config as new
        self.assertIs(old, new)
        self.assertEqual(new.__spec__.name, "aicomm_benchmark.config")

    def test_legacy_resources(self):
        import dl_comm.config
        import aicomm_benchmark.config
        self.assertEqual(aicomm_benchmark.config.__spec__.name, 'aicomm_benchmark.config')
        self.assertTrue(importlib.resources.files('aicomm_benchmark.config').joinpath('config_spec.json').is_file())

if __name__ == '__main__':
    unittest.main()
