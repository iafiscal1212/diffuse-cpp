#!/usr/bin/env python3
"""Regression tests for the dump-logits Python wrapper."""

import importlib.util
import os
import stat
import tempfile
import unittest

import numpy as np


PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VALIDATOR_PATH = os.path.join(PROJECT_DIR, "tools", "validate-logits.py")
VALIDATOR_SPEC = importlib.util.spec_from_file_location(
    "diffuse_validate_logits", VALIDATOR_PATH)
VALIDATOR = importlib.util.module_from_spec(VALIDATOR_SPEC)
VALIDATOR_SPEC.loader.exec_module(VALIDATOR)


class ValidateLogitsTest(unittest.TestCase):
    def test_run_cpp_reads_shape_and_logits(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_dump = os.path.join(tmpdir, "fake-dump-logits")
            with open(fake_dump, "w", encoding="utf-8") as script:
                script.write(
                    "#!/usr/bin/env python3\n"
                    "import struct, sys\n"
                    "output = sys.argv[sys.argv.index('-o') + 1]\n"
                    "with open(output, 'wb') as f:\n"
                    "    f.write(struct.pack('<ii6f', 2, 3, 1, 2, 3, 4, 5, 6))\n"
                )
            os.chmod(fake_dump, os.stat(fake_dump).st_mode | stat.S_IXUSR)

            logits = VALIDATOR.run_cpp(
                "unused.gguf", fake_dump, [10, 11], n_threads=2)

        np.testing.assert_array_equal(
            logits,
            np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32),
        )


if __name__ == "__main__":
    unittest.main()
