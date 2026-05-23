"""Financial analytics and backtesting utilities."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def signal_backtest(
    frame: pd.DataFrame,
    score_col: str,
    return_col: str = "forward_return_21d",
    cost_bps: float = 10.0,
) -> dict[str, float]:
    """Convert a prediction score into long/short positions and risk metrics."""

    data = frame[[score_col, return_col]].replace([np.inf, -np.inf], np.nan).dropna()
    if data.empty:
        return {"sharpe": 0.0, "hit_rate": 0.0, "max_drawdown": 0.0, "total_return": 0.0}

    threshold = data[score_col].median()
    positions = np.where(data[score_col] >= threshold, 1.0, -1.0)
    turnover_cost = cost_bps / 10_000
    pnl = positions * data[return_col].to_numpy(dtype=float) - turnover_cost
    equity = np.cumprod(1 + pnl)
    running_max = np.maximum.accumulate(equity)
    drawdown = equity / running_max - 1
    sharpe = 0.0 if pnl.std() == 0 else float(pnl.mean() / pnl.std() * math.sqrt(12))
    return {
        "sharpe": sharpe,
        "hit_rate": float((pnl > 0).mean()),
        "max_drawdown": float(drawdown.min()),
        "total_return": float(equity[-1] - 1),
    }


def ablation_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Run required feature-group ablation using deterministic scores."""

    variants = {
        "A_traditional": "momentum_21d",
        "B_traditional_material": "mqi_21d_trend",
        "C_crossdomain": "material_quality_shock",
        "D_full_model": "full_signal_score",
    }
    out = []
    scored = frame.copy()
    scored["full_signal_score"] = (
        scored["momentum_21d"].fillna(0)
        + 0.015 * scored["mqi_21d_trend"].fillna(0)
        - scored["supply_disruption_prob"].fillna(0) * 0.03
        + scored["green_value_spread"].fillna(0) * 0.002
    )
    for name, column in variants.items():
        metrics = signal_backtest(scored, column)
        metrics["variant"] = name
        out.append(metrics)
    return pd.DataFrame(out)[
        ["variant", "sharpe", "hit_rate", "max_drawdown", "total_return"]
    ]


def bootstrap_sharpe_difference(
    frame: pd.DataFrame, score_a: str, score_b: str, n: int = 1000, seed: int = 7
) -> dict[str, float]:
    """Estimate a confidence interval for Sharpe improvement."""

    rng = np.random.default_rng(seed)
    data = frame[[score_a, score_b, "forward_return_21d"]].dropna().reset_index(drop=True)
    if len(data) < 10:
        return {"mean_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    diffs = []
    for _ in range(n):
        sample = data.iloc[rng.integers(0, len(data), len(data))]
        a = signal_backtest(sample, score_a)["sharpe"]
        b = signal_backtest(sample, score_b)["sharpe"]
        diffs.append(b - a)
    return {
        "mean_diff": float(np.mean(diffs)),
        "ci_low": float(np.quantile(diffs, 0.025)),
        "ci_high": float(np.quantile(diffs, 0.975)),
    }

