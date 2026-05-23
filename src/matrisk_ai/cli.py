"""Command-line workflows for generating submission artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .data import dataset_inventory, load_bundle, project_root
from .esg import esg_signal_summary
from .features import (
    bridge_risk_features,
    build_commodity_features,
    build_material_features,
    merge_market_material_features,
)
from .finance import ablation_summary, bootstrap_sharpe_difference
from .infrastructure import catastrophe_loss_distribution, portfolio_credit_summary, predict_rul
from .inverse_design import generate_candidate_compositions
from .models import RidgeModel, regression_metrics, temporal_train_test
from .simulator import run_campaign_level, scorecard
from .validation import bridge_validation_report, material_validation_report


def run_pipeline(root: Path | None = None) -> dict[str, object]:
    """Run the end-to-end MatRisk AI pipeline."""

    root = root or project_root()
    artifacts = root / "artifacts"
    processed = root / "data" / "processed"
    artifacts.mkdir(exist_ok=True)
    processed.mkdir(parents=True, exist_ok=True)

    bundle = load_bundle(root)
    inventory = dataset_inventory(root)
    inventory.to_csv(artifacts / "dataset_inventory.csv", index=False)

    material_features = build_material_features(bundle.materials)
    material_features.to_csv(processed / "material_features.csv", index=False)
    material_validation_report(bundle.materials).to_csv(
        artifacts / "material_validation_report.csv", index=False
    )
    bridge_validation_report(bundle.bridges).to_csv(
        artifacts / "bridge_validation_report.csv", index=False
    )

    commodity_features = build_commodity_features(bundle.commodities)
    market = merge_market_material_features(commodity_features, bundle.crossdomain)
    market.to_csv(processed / "market_material_features.csv", index=False)

    features = [
        "n_elements",
        "spacegroup_number",
        "energy_above_hull_eV",
        "band_gap_eV",
        "density_g_cm3",
        "atomic_z_mean",
        "atomic_z_range",
        "composition_entropy",
        "stability_margin",
    ]
    material_metrics = []
    material_models = {}
    for target in [
        "formation_energy_per_atom_eV",
        "bulk_modulus_GPa",
        "shear_modulus_GPa",
        "poisson_ratio",
    ]:
        train, test = temporal_train_test(material_features.reset_index(), "index")
        model = RidgeModel.fit(train, features, target, alpha=5)
        preds = model.predict(test)
        metrics = regression_metrics(test[target].to_numpy(), preds)
        metrics["target"] = target
        material_metrics.append(metrics)
        material_models[target] = model
    pd.DataFrame(material_metrics).to_csv(
        artifacts / "material_model_metrics.csv", index=False
    )
    material_models["bulk_modulus_GPa"].feature_importance().to_csv(
        artifacts / "material_feature_importance.csv", index=False
    )

    ablation = ablation_summary(market)
    ablation.to_csv(artifacts / "commodity_ablation.csv", index=False)
    market["full_signal_score"] = (
        market["momentum_21d"].fillna(0)
        + 0.015 * market["mqi_21d_trend"].fillna(0)
        - market["supply_disruption_prob"].fillna(0) * 0.03
        + market["green_value_spread"].fillna(0) * 0.002
    )
    bootstrap = bootstrap_sharpe_difference(
        market.dropna(subset=["forward_return_21d"]),
        "momentum_21d",
        "full_signal_score",
        n=500,
    )

    scored_bridges = predict_rul(bridge_risk_features(bundle.bridges))
    scored_bridges.to_csv(processed / "infrastructure_risk_scores.csv", index=False)
    credit = portfolio_credit_summary(scored_bridges)
    cat = catastrophe_loss_distribution(bundle.failures, n_paths=5000)
    esg = esg_signal_summary(bundle.crossdomain)
    esg.to_csv(artifacts / "esg_scores.csv", index=False)
    candidates = generate_candidate_compositions(bundle.element_prices).head(10)
    candidates.to_csv(artifacts / "inverse_design_candidates.csv", index=False)

    campaign = scorecard(
        [
            run_campaign_level(1, bundle.crossdomain, scored_bridges),
            run_campaign_level(2, bundle.crossdomain, scored_bridges),
        ]
    )
    campaign.to_csv(artifacts / "matrisk_lab_scorecard.csv", index=False)

    summary = {
        "datasets": inventory.to_dict(orient="records"),
        "material_physics_pass_rate_min": float(
            pd.read_csv(artifacts / "material_validation_report.csv")["pass_rate"].min()
        ),
        "commodity_best_variant": ablation.sort_values("sharpe", ascending=False)
        .iloc[0]
        .to_dict(),
        "sharpe_bootstrap_full_vs_traditional": bootstrap,
        "credit_summary": credit,
        "catastrophe_summary": cat,
        "top_green_bond_candidate": esg.iloc[0].to_dict(),
        "matrisk_lab_average_score": float(campaign["total"].mean()),
    }
    (artifacts / "executive_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    return summary


def main() -> None:
    """CLI entry point."""

    summary = run_pipeline()
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
