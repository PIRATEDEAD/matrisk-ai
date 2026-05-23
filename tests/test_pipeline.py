from pathlib import Path
import unittest

from matrisk_ai.cli import run_pipeline


class PipelineTests(unittest.TestCase):
    def test_pipeline_writes_summary(self):
        root = Path(__file__).resolve().parents[1]
        summary = run_pipeline(root)
        self.assertIn("commodity_best_variant", summary)
        self.assertTrue((root / "artifacts" / "executive_summary.json").exists())


if __name__ == "__main__":
    unittest.main()
