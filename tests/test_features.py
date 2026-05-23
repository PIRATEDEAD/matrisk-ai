import unittest

from matrisk_ai.data import load_csv
from matrisk_ai.features import build_material_features, parse_formula


class FeatureTests(unittest.TestCase):
    def test_parse_formula_counts_atoms(self):
        counts = parse_formula("Al3Rh4W3")
        self.assertEqual(counts["Al"], 3)
        self.assertEqual(counts["Rh"], 4)
        self.assertEqual(counts["W"], 3)

    def test_material_features_include_physics_columns(self):
        materials = load_csv("materials").head(10)
        features = build_material_features(materials)
        self.assertIn("young_modulus_from_shear_GPa", features.columns)
        self.assertIn("elastic_relative_error", features.columns)
        self.assertTrue(features["specific_stiffness"].notna().all())


if __name__ == "__main__":
    unittest.main()
