"""Parent-side acceptance tests against real standalone CLI."""
import subprocess
import tempfile
from pathlib import Path
import unittest

import sys
PYTHON = sys.executable
DRIVER = Path(__file__).with_name('standalone.py')

class Acceptance(unittest.TestCase):
    def test_refuses_stale_output_before_build_or_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'existing'
            output.mkdir()
            (output / 'measurements.json').write_text('{"rows": []}')
            result = subprocess.run([PYTHON, str(DRIVER), '--hosts', 'a,b', '--out', str(output)],
                                    capture_output=True, text=True, timeout=10)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse((output / 'build').exists(), 'must reject before spawning compilers')
            self.assertRegex(result.stderr + result.stdout, '(?i)exist|fresh|empty|stale')

if __name__ == '__main__':
    unittest.main()
