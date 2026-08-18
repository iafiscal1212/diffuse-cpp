#!/usr/bin/env python3
"""Regression tests for tokenizer-specific mask removal."""

import importlib.util
import os
import unittest


PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GENERATOR_PATH = os.path.join(PROJECT_DIR, "tools", "generate.py")
GENERATOR_SPEC = importlib.util.spec_from_file_location(
    "diffuse_generate", GENERATOR_PATH)
GENERATOR = importlib.util.module_from_spec(GENERATOR_SPEC)
GENERATOR_SPEC.loader.exec_module(GENERATOR)


class GenerateTest(unittest.TestCase):
    def test_remove_mask_tokens_uses_tokenizer_id(self):
        tokens = [7, 200, 8, 126336, 9]
        self.assertEqual(
            GENERATOR.remove_mask_tokens(tokens, 200),
            [7, 8, 126336, 9],
        )

    def test_missing_mask_metadata_preserves_tokens(self):
        tokens = [7, 8, 9]
        self.assertIs(GENERATOR.remove_mask_tokens(tokens, None), tokens)


if __name__ == "__main__":
    unittest.main()
