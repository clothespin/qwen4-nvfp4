"""Tests for qwen4_nvfp4_convert.py's release metadata: the authorship fields are taken from the release's model id,
not from the converter's folder-name heuristics on the temporary view dir ("...-Strata.view" would become
general.finetune "NVFP4-Strata.view"). Nothing is downloaded and no checkpoint is read.

    python -m unittest tools.test_qwen4_nvfp4_convert  (from the repository root)
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import qwen4_nvfp4_convert as C                    # imports the vendored converter's model class (transformers)
except ImportError as exc:
    raise unittest.SkipTest("conversion dependencies not installed: %s" % exc)


class ReleaseMetadata(unittest.TestCase):
    def test_the_release_model_id_gives_its_three_fields(self):
        self.assertEqual(C.release_metadata("Qwen4-35B-A3B-NVFP4-Strata"),
                         {"general.basename": "Qwen4", "general.finetune": "NVFP4-Strata",
                          "general.size_label": "35B-A3B"})

    def test_the_view_dir_suffix_does_not_leak_in(self):
        self.assertEqual(C.release_metadata("Qwen4-35B-A3B-NVFP4-Strata")["general.finetune"], "NVFP4-Strata")
        self.assertNotIn(".view", " ".join(C.release_metadata("Qwen4-35B-A3B-NVFP4-Strata").values()))

    def test_a_plain_model_id_keeps_what_it_can_name(self):
        self.assertEqual(C.release_metadata("Qwen4-35B-A3B")["general.size_label"], "35B-A3B")


if __name__ == "__main__":
    unittest.main()
