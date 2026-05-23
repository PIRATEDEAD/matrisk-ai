"""FastAPI service for MatRisk AI outputs."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from fastapi import FastAPI

from matrisk_ai.cli import run_pipeline
from matrisk_ai.data import project_root

app = FastAPI(title="MatRisk AI", version="1.0.0")


@app.get("/health")
def health() -> dict[str, str]:
    """Health check."""

    return {"status": "ok"}


@app.post("/run-pipeline")
def run_pipeline_endpoint() -> dict[str, object]:
    """Run the end-to-end pipeline and return summary metrics."""

    return run_pipeline()


@app.get("/summary")
def summary() -> dict[str, object]:
    """Return the latest generated executive summary."""

    path = project_root() / "artifacts" / "executive_summary.json"
    if not path.exists():
        return run_pipeline()
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/infrastructure/top-risk")
def top_risk_assets(limit: int = 10) -> list[dict[str, object]]:
    """Return highest expected-loss bridge assets."""

    path = project_root() / "data" / "processed" / "infrastructure_risk_scores.csv"
    if not path.exists():
        run_pipeline()
    frame = pd.read_csv(path)
    return (
        frame.sort_values("expected_loss_M", ascending=False)
        .head(limit)
        .to_dict(orient="records")
    )
