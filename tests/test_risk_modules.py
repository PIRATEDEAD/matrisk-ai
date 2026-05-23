import unittest

from matrisk_ai.data import load_csv
from matrisk_ai.esg import esg_signal_summary
from matrisk_ai.infrastructure import predict_rul, portfolio_credit_summary
from matrisk_ai.inverse_design import generate_candidate_compositions
from matrisk_ai.validation import material_validation_report


class RiskModuleTests(unittest.TestCase):
    def test_material_validation_reports_all_checks(self):
        report = material_validation_report(load_csv("materials"))
        self.assertGreaterEqual(report["check"].nunique(), 5)
        self.assertTrue(report["pass_rate"].between(0, 1).all())

    def test_bridge_expected_loss_is_nonnegative(self):
        scored = predict_rul(load_csv("bridges").head(50))
        summary = portfolio_credit_summary(scored)
        self.assertGreaterEqual(summary["expected_loss_M"], 0)
        self.assertTrue(scored["pd_5y"].between(0, 1).all())

    def test_inverse_design_respects_fraction_sum(self):
        candidates = generate_candidate_compositions(load_csv("element_prices"), n_candidates=20)
        fraction_cols = [c for c in candidates.columns if c.startswith("frac_")]
        sums = candidates[fraction_cols].sum(axis=1)
        self.assertTrue(((sums - 1).abs() < 1e-9).all())

    def test_esg_summary_scores_commodities(self):
        summary = esg_signal_summary(load_csv("crossdomain"))
        self.assertIn("green_bond_score", summary.columns)
        self.assertGreater(len(summary), 0)


if __name__ == "__main__":
    unittest.main()
