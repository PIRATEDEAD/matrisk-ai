"""Physical and financial plausibility checks."""

from __future__ import annotations

import pandas as pd


def material_validation_report(materials: pd.DataFrame) -> pd.DataFrame:
    """Check the main physics constraints described in the assignment brief."""

    checks = {
        "bulk_modulus_positive": materials["bulk_modulus_GPa"] > 0,
        "shear_modulus_positive": materials["shear_modulus_GPa"] > 0,
        "poisson_bounds": materials["poisson_ratio"].between(-1, 0.5, inclusive="neither"),
        "density_positive": materials["density_g_cm3"] > 0,
        "stable_has_negative_formation_energy": ~(
            (materials["is_stable"] == 1)
            & (materials["formation_energy_per_atom_eV"] >= 0)
        ),
    }

    k = materials["bulk_modulus_GPa"]
    g = materials["shear_modulus_GPa"]
    nu = materials["poisson_ratio"]
    e_from_g = 2 * g * (1 + nu)
    e_from_k = 3 * k * (1 - 2 * nu)
    denom = ((e_from_g.abs() + e_from_k.abs()) / 2).replace(0, pd.NA)
    elastic_error = ((e_from_g - e_from_k).abs() / denom).fillna(0)
    checks["elastic_consistency_30pct"] = elastic_error <= 0.30

    return pd.DataFrame(
        [
            {
                "check": name,
                "pass_rate": float(mask.mean()),
                "failures": int((~mask).sum()),
                "total": int(len(mask)),
            }
            for name, mask in checks.items()
        ]
    )


def bridge_validation_report(bridges: pd.DataFrame) -> pd.DataFrame:
    """Validate bridge data used by the RUL and credit modules."""

    checks = {
        "condition_rating_range": bridges["condition_rating"].between(1, 9),
        "remaining_not_above_original": bridges["remaining_thickness_mm"]
        <= bridges["original_thickness_mm"],
        "corrosion_nonnegative": bridges["corrosion_rate_mm_yr"] >= 0,
        "loan_nonnegative": bridges["loan_outstanding_M"] >= 0,
        "premium_nonnegative": bridges["insurance_premium_K_yr"] >= 0,
    }
    return pd.DataFrame(
        [
            {
                "check": name,
                "pass_rate": float(mask.mean()),
                "failures": int((~mask).sum()),
                "total": int(len(mask)),
            }
            for name, mask in checks.items()
        ]
    )


def no_future_leakage(frame: pd.DataFrame, date_col: str, group_col: str) -> bool:
    """Confirm that each grouped time series is sorted by date."""

    ordered = frame.sort_values([group_col, date_col])
    return ordered[[date_col, group_col]].equals(frame[[date_col, group_col]])

