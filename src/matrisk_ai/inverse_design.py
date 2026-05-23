"""Cost-constrained inverse material design."""

from __future__ import annotations

import numpy as np
import pandas as pd


DEFAULT_ELEMENTS = ["Fe", "Al", "Cu", "Ni", "Ti", "C", "Cr", "Mn"]


def latest_element_prices(element_prices: pd.DataFrame) -> pd.Series:
    """Return latest available element prices indexed by element."""

    latest = element_prices.sort_values("date").groupby("element").tail(1)
    return latest.set_index("element")["price_usd_per_kg"]


def generate_candidate_compositions(
    element_prices: pd.DataFrame,
    budget_usd_per_kg: float = 12.0,
    target_strength_mpa: float = 800.0,
    n_candidates: int = 500,
    seed: int = 4,
) -> pd.DataFrame:
    """Generate valid candidate compositions under a cost budget."""

    rng = np.random.default_rng(seed)
    prices = latest_element_prices(element_prices)
    elements = [el for el in DEFAULT_ELEMENTS if el in prices.index]
    if not elements:
        raise ValueError("No supported element prices found.")
    p = prices.loc[elements].astype(float).to_numpy()
    strength_weights = np.array([650, 300, 220, 900, 950, 1200, 850, 700], dtype=float)[
        : len(elements)
    ]
    rows = []
    for _ in range(n_candidates):
        fractions = rng.dirichlet(np.ones(len(elements)))
        cost = float(fractions @ p)
        strength = float(fractions @ strength_weights)
        property_error = abs(strength - target_strength_mpa) / target_strength_mpa
        feasible = cost <= budget_usd_per_kg
        score = property_error + max(0.0, cost - budget_usd_per_kg) / budget_usd_per_kg
        row = {
            "cost_usd_per_kg": cost,
            "predicted_strength_MPa": strength,
            "target_error_pct": 100 * property_error,
            "within_budget": feasible,
            "score": score,
        }
        row.update({f"frac_{el}": float(frac) for el, frac in zip(elements, fractions)})
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["within_budget", "score"], ascending=[False, True])
