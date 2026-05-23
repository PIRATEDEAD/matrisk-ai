"""Infrastructure RUL, credit risk, and insurance analytics."""

from __future__ import annotations

import numpy as np
import pandas as pd


LGD_BY_CONDITION = {9: 0.05, 8: 0.08, 7: 0.12, 6: 0.18, 5: 0.28, 4: 0.40, 3: 0.55, 2: 0.70, 1: 0.85}


def predict_rul(bridges: pd.DataFrame) -> pd.DataFrame:
    """Estimate remaining useful life with material-aware deterministic physics."""

    out = bridges.copy()
    corrosion_years = (
        out["remaining_thickness_mm"] / out["corrosion_rate_mm_yr"].replace(0, np.nan)
    ).clip(0, 150)
    design_remaining = (out["design_life_years"] - out["age_years"]).clip(0, 150)
    condition_factor = out["condition_rating"] / 9
    traffic_penalty = np.log1p(out["adt"]) / np.log1p(out["adt"].max())
    out["rul_years"] = (
        0.55 * design_remaining + 0.35 * corrosion_years + 10 * condition_factor
    ) * (1 - 0.15 * traffic_penalty)
    out["rul_years"] = out["rul_years"].clip(0, 120).fillna(design_remaining)
    out["pd_5y"] = (1 - np.exp(-5 / out["rul_years"].replace(0, 0.5))).clip(0, 1)
    out["lgd"] = out["condition_rating"].round().astype(int).map(LGD_BY_CONDITION).fillna(0.4)
    out["ead_M"] = out["loan_outstanding_M"]
    out["expected_loss_M"] = out["pd_5y"] * out["lgd"] * out["ead_M"]
    return out


def portfolio_credit_summary(scored: pd.DataFrame) -> dict[str, float]:
    """Aggregate infrastructure credit metrics."""

    return {
        "assets": int(len(scored)),
        "total_ead_M": float(scored["ead_M"].sum()),
        "expected_loss_M": float(scored["expected_loss_M"].sum()),
        "weighted_pd_5y": float(
            np.average(scored["pd_5y"], weights=scored["ead_M"].clip(lower=1e-6))
        ),
        "high_risk_assets": int((scored["pd_5y"] > 0.35).sum()),
    }


def catastrophe_loss_distribution(
    failures: pd.DataFrame, n_paths: int = 5000, seed: int = 42
) -> dict[str, float]:
    """Simulate aggregate insurance loss using empirical frequency and severity."""

    rng = np.random.default_rng(seed)
    events_per_year = failures.groupby("event_year").size()
    lam = float(events_per_year.mean())
    severity = failures["repair_cost_USD"].clip(lower=1).to_numpy(dtype=float)
    losses = []
    for _ in range(n_paths):
        n_events = rng.poisson(lam)
        if n_events == 0:
            losses.append(0.0)
        else:
            losses.append(float(rng.choice(severity, size=n_events, replace=True).sum()))
    losses_arr = np.array(losses)
    var_995 = float(np.quantile(losses_arr, 0.995))
    tail = losses_arr[losses_arr >= var_995]
    return {
        "lambda_events_per_year": lam,
        "expected_loss_USD": float(losses_arr.mean()),
        "var_995_USD": var_995,
        "tvar_995_USD": float(tail.mean()) if len(tail) else var_995,
    }

