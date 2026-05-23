"""Feature engineering for material, commodity, and cross-domain signals."""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
import pandas as pd


ATOMIC_NUMBERS = {
    "H": 1,
    "C": 6,
    "N": 7,
    "O": 8,
    "F": 9,
    "Mg": 12,
    "Al": 13,
    "Si": 14,
    "P": 15,
    "S": 16,
    "Cl": 17,
    "Ca": 20,
    "Ti": 22,
    "V": 23,
    "Cr": 24,
    "Mn": 25,
    "Fe": 26,
    "Co": 27,
    "Ni": 28,
    "Cu": 29,
    "Zn": 30,
    "Ga": 31,
    "Ge": 32,
    "Sr": 38,
    "Y": 39,
    "Zr": 40,
    "Nb": 41,
    "Mo": 42,
    "Rh": 45,
    "Pd": 46,
    "Ag": 47,
    "Sn": 50,
    "Ba": 56,
    "La": 57,
    "Ce": 58,
    "Nd": 60,
    "Sm": 62,
    "Gd": 64,
    "Dy": 66,
    "W": 74,
    "Ta": 73,
    "Pt": 78,
    "Au": 79,
    "Pb": 82,
}


def parse_formula(formula: str) -> Counter[str]:
    """Parse a simple chemical formula into element counts.

    The project formulas use direct element-count notation. Unknown elements are
    retained with a neutral atomic number during feature generation.
    """

    tokens = re.findall(r"([A-Z][a-z]?)([0-9.]*)", formula)
    counts: Counter[str] = Counter()
    for element, raw_count in tokens:
        counts[element] += float(raw_count) if raw_count else 1.0
    return counts


def formula_features(formula: str) -> dict[str, float]:
    """Create composition descriptors from a chemical formula."""

    counts = parse_formula(formula)
    total = sum(counts.values()) or 1.0
    zs = np.array([ATOMIC_NUMBERS.get(el, 40) for el in counts], dtype=float)
    weights = np.array([count / total for count in counts.values()], dtype=float)
    entropy = -float(np.sum(weights * np.log(weights + 1e-12)))
    return {
        "formula_n_unique": float(len(counts)),
        "formula_atom_count": float(total),
        "atomic_z_mean": float(np.sum(zs * weights)),
        "atomic_z_min": float(zs.min()) if len(zs) else 0.0,
        "atomic_z_max": float(zs.max()) if len(zs) else 0.0,
        "atomic_z_range": float(zs.max() - zs.min()) if len(zs) else 0.0,
        "composition_entropy": entropy,
    }


def build_material_features(materials: pd.DataFrame) -> pd.DataFrame:
    """Build material features and physics-derived diagnostics."""

    parsed = pd.DataFrame([formula_features(f) for f in materials["formula"]])
    out = pd.concat([materials.reset_index(drop=True), parsed], axis=1)
    out["young_modulus_from_shear_GPa"] = 2 * out["shear_modulus_GPa"] * (
        1 + out["poisson_ratio"]
    )
    out["young_modulus_from_bulk_GPa"] = 3 * out["bulk_modulus_GPa"] * (
        1 - 2 * out["poisson_ratio"]
    )
    denom = (
        out["young_modulus_from_shear_GPa"].abs()
        + out["young_modulus_from_bulk_GPa"].abs()
    ) / 2
    out["elastic_relative_error"] = (
        out["young_modulus_from_shear_GPa"] - out["young_modulus_from_bulk_GPa"]
    ).abs() / denom.replace(0, np.nan)
    out["stability_margin"] = -out["formation_energy_per_atom_eV"] - out[
        "energy_above_hull_eV"
    ]
    out["specific_stiffness"] = out["bulk_modulus_GPa"] / out["density_g_cm3"]
    return out


def build_commodity_features(commodities: pd.DataFrame) -> pd.DataFrame:
    """Create point-in-time commodity features from prices."""

    frames = []
    for _, group in commodities.sort_values(["commodity", "date"]).groupby("commodity"):
        g = group.copy()
        close = g["close"]
        returns = close.pct_change()
        for window in (5, 10, 21, 63):
            g[f"calc_return_{window}d"] = close.pct_change(window)
            g[f"calc_vol_{window}d_ann"] = returns.rolling(window).std() * math.sqrt(252)
            g[f"calc_sma_{window}d"] = close.rolling(window).mean()
        g["forward_return_21d"] = close.shift(-21) / close - 1
        g["target_up_21d"] = (g["forward_return_21d"] > 0).astype(int)
        frames.append(g)
    return pd.concat(frames, ignore_index=True)


def merge_market_material_features(
    commodities: pd.DataFrame, crossdomain: pd.DataFrame
) -> pd.DataFrame:
    """Merge commodity prices with material-financial cross-domain signals."""

    merged = commodities.merge(crossdomain, on=["date", "commodity"], how="inner")
    merged["material_quality_shock"] = -merged["mqi_21d_trend"].fillna(0) * merged[
        "supply_disruption_prob"
    ]
    merged["green_value_spread"] = merged["green_premium_per_kg"] * (
        merged["carbon_intensity_virgin"] - merged["carbon_intensity_recycled"]
    )
    merged["market_concentration_risk"] = merged["herfindahl_index"] * merged[
        "supply_disruption_prob"
    ]
    return merged


def bridge_risk_features(bridges: pd.DataFrame) -> pd.DataFrame:
    """Derive deterministic infrastructure risk features."""

    out = bridges.copy()
    out["thickness_loss_pct"] = 1 - (
        out["remaining_thickness_mm"] / out["original_thickness_mm"].replace(0, np.nan)
    )
    out["age_ratio"] = out["age_years"] / out["design_life_years"].replace(0, np.nan)
    out["strength_margin"] = (
        out["tensile_strength_MPa"] - out["yield_strength_MPa"]
    ) / out["tensile_strength_MPa"].replace(0, np.nan)
    out["traffic_stress"] = out["adt"] / out["deck_area_sqft"].replace(0, np.nan)
    return out.fillna(0)
