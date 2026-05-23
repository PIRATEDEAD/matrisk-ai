"""ESG and green-bond scoring."""

from __future__ import annotations

import pandas as pd


def esg_signal_summary(crossdomain: pd.DataFrame) -> pd.DataFrame:
    """Summarise carbon intensity and green premium by commodity."""

    summary = (
        crossdomain.groupby("commodity")
        .agg(
            virgin_carbon=("carbon_intensity_virgin", "mean"),
            recycled_carbon=("carbon_intensity_recycled", "mean"),
            green_premium=("green_premium_per_kg", "mean"),
            substitution_elasticity=("substitution_elasticity", "mean"),
            mqi=("mqi", "mean"),
        )
        .reset_index()
    )
    summary["carbon_savings_pct"] = (
        1 - summary["recycled_carbon"] / summary["virgin_carbon"]
    ).clip(0, 1)
    summary["green_bond_score"] = (
        45 * summary["carbon_savings_pct"]
        + 25 * (summary["mqi"] / 100)
        + 20 * summary["substitution_elasticity"].clip(0, 1)
        + 10 * (1 - summary["green_premium"].rank(pct=True))
    )
    summary["green_bond_eligible"] = summary["green_bond_score"] >= 65
    return summary.sort_values("green_bond_score", ascending=False)

