"""Five-page Streamlit dashboard for MatRisk AI."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from matrisk_ai.cli import run_pipeline  # noqa: E402
from matrisk_ai.data import load_bundle  # noqa: E402
from matrisk_ai.esg import esg_signal_summary  # noqa: E402
from matrisk_ai.features import (  # noqa: E402
    build_commodity_features,
    build_material_features,
    merge_market_material_features,
)
from matrisk_ai.infrastructure import predict_rul  # noqa: E402
from matrisk_ai.inverse_design import generate_candidate_compositions  # noqa: E402


st.set_page_config(page_title="MatRisk AI", layout="wide")


@st.cache_data
def get_data():
    run_pipeline(ROOT)
    return load_bundle(ROOT)


bundle = get_data()
page = st.sidebar.radio(
    "MatRisk AI",
    [
        "Material Property Explorer",
        "Commodity Signal Dashboard",
        "Infrastructure Risk Scorer",
        "Inverse Material Designer",
        "ESG Impact Analyser",
        "MatRisk Lab",
    ],
)

if page == "Material Property Explorer":
    st.title("Material Property Explorer")
    materials = build_material_features(bundle.materials)
    formula = st.text_input("Chemical formula", value=str(materials.iloc[0]["formula"]))
    row = materials[materials["formula"].str.lower() == formula.lower()]
    if row.empty:
        st.warning("Formula not found in the dataset. Showing the nearest available material.")
        row = materials.head(1)
    st.metric("Bulk modulus", f"{row.iloc[0]['bulk_modulus_GPa']:.2f} GPa")
    st.metric("Shear modulus", f"{row.iloc[0]['shear_modulus_GPa']:.2f} GPa")
    st.metric("Elastic consistency error", f"{row.iloc[0]['elastic_relative_error']:.1%}")
    st.dataframe(row.T.rename(columns={row.index[0]: "value"}), use_container_width=True)

if page == "Commodity Signal Dashboard":
    st.title("Commodity Signal Dashboard")
    market = merge_market_material_features(
        build_commodity_features(bundle.commodities), bundle.crossdomain
    )
    commodity = st.selectbox("Commodity", sorted(market["commodity"].unique()))
    view = market[market["commodity"] == commodity].sort_values("date").tail(365)
    st.line_chart(view.set_index("date")[["close", "sma_21", "sma_63"]])
    c1, c2, c3 = st.columns(3)
    c1.metric("Latest MQI", f"{view.iloc[-1]['mqi']:.1f}")
    c2.metric("Supply disruption probability", f"{view.iloc[-1]['supply_disruption_prob']:.1%}")
    c3.metric("Green value spread", f"{view.iloc[-1]['green_value_spread']:.3f}")
    st.bar_chart(view.set_index("date")[["mqi_21d_trend", "material_quality_shock"]])

if page == "Infrastructure Risk Scorer":
    st.title("Infrastructure Risk Scorer")
    scored = predict_rul(bundle.bridges)
    bridge_id = st.selectbox("Bridge", scored.sort_values("expected_loss_M", ascending=False)["bridge_id"].head(50))
    selected = scored[scored["bridge_id"] == bridge_id].iloc[0]
    c1, c2, c3 = st.columns(3)
    c1.metric("RUL", f"{selected['rul_years']:.1f} years")
    c2.metric("5-year PD", f"{selected['pd_5y']:.1%}")
    c3.metric("Expected loss", f"${selected['expected_loss_M']:.2f}M")
    st.dataframe(scored.sort_values("expected_loss_M", ascending=False).head(25), use_container_width=True)

if page == "Inverse Material Designer":
    st.title("Inverse Material Designer")
    budget = st.slider("Cost budget (USD/kg)", 1.0, 100.0, 12.0)
    strength = st.slider("Target tensile strength (MPa)", 100.0, 1500.0, 800.0)
    candidates = generate_candidate_compositions(
        bundle.element_prices, budget_usd_per_kg=budget, target_strength_mpa=strength
    ).head(10)
    st.dataframe(candidates, use_container_width=True)
    st.scatter_chart(candidates, x="cost_usd_per_kg", y="predicted_strength_MPa")

if page == "ESG Impact Analyser":
    st.title("ESG Impact Analyser")
    esg = esg_signal_summary(bundle.crossdomain)
    st.dataframe(esg, use_container_width=True)
    st.bar_chart(esg.set_index("commodity")[["carbon_savings_pct", "green_bond_score"]])

if page == "MatRisk Lab":
    st.title("MatRisk Lab")
    summary_path = ROOT / "artifacts" / "executive_summary.json"
    if not summary_path.exists():
        run_pipeline(ROOT)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    st.metric("Average campaign score", f"{summary['matrisk_lab_average_score']:.0f}/1000")
    scorecard = pd.read_csv(ROOT / "artifacts" / "matrisk_lab_scorecard.csv")
    st.dataframe(scorecard, use_container_width=True)
