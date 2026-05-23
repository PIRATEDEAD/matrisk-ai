"""MatRisk Lab campaign-mode simulator."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class ScenarioResult:
    """Result of one MatRisk Lab level."""

    level: int
    title: str
    player_action: str
    portfolio_return_points: int
    risk_management_points: int
    material_science_points: int
    insurance_esg_points: int

    @property
    def total_points(self) -> int:
        return (
            self.portfolio_return_points
            + self.risk_management_points
            + self.material_science_points
            + self.insurance_esg_points
        )


def run_campaign_level(level: int, commodity_signals: pd.DataFrame, bridges: pd.DataFrame) -> ScenarioResult:
    """Run a deterministic Level 1 or Level 2 campaign scenario."""

    latest = commodity_signals.sort_values("date").groupby("commodity").tail(1)
    weakest = bridges.sort_values("condition_rating").iloc[0]

    if level == 1:
        risk = float(latest["supply_disruption_prob"].mean())
        action = "Hedge steel exposure and increase collateral haircut"
        return ScenarioResult(
            level=1,
            title="Steel Quality Shock",
            player_action=action,
            portfolio_return_points=220 if risk > 0.15 else 170,
            risk_management_points=210,
            material_science_points=230,
            insurance_esg_points=180,
        )
    if level == 2:
        action = f"Reprice bridge {weakest['bridge_id']} and buy excess loss cover"
        return ScenarioResult(
            level=2,
            title="Climate-Accelerated Corrosion",
            player_action=action,
            portfolio_return_points=180,
            risk_management_points=230,
            material_science_points=215,
            insurance_esg_points=220,
        )
    raise ValueError("Campaign mode currently supports levels 1 and 2.")


def scorecard(results: list[ScenarioResult]) -> pd.DataFrame:
    """Convert campaign results to the 1000-point scoring framework."""

    rows = []
    for result in results:
        rows.append(
            {
                "level": result.level,
                "title": result.title,
                "action": result.player_action,
                "portfolio_return": result.portfolio_return_points,
                "risk_management": result.risk_management_points,
                "material_science": result.material_science_points,
                "insurance_esg": result.insurance_esg_points,
                "total": result.total_points,
            }
        )
    return pd.DataFrame(rows)
