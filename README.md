# MatRisk AI

Predictive material intelligence for financial risk modelling, commodity valuation, infrastructure asset analytics, insurance pricing, ESG scoring, and the MatRisk Lab simulation game.

This repository contains the MatRisk AI project implementation using the DS1-DS6 datasets. It covers material property analysis, market signal generation, infrastructure risk scoring, insurance tail-risk modelling, ESG scoring, inverse design, dashboard delivery, and API access.

## Architecture

```mermaid
flowchart LR
  A["Raw datasets<br/>DS1-DS6"] --> B["Validation<br/>physics and data checks"]
  B --> C["Feature engineering<br/>material, market, bridge"]
  C --> D["Material models<br/>physics constraints + ridge regression"]
  C --> E["Commodity alpha<br/>material signal ablation"]
  C --> F["Infrastructure risk<br/>RUL, PD, LGD, EL"]
  C --> G["Insurance and ESG<br/>TVaR, carbon, green score"]
  D --> H["Inverse design<br/>cost-constrained compositions"]
  E --> I["MatRisk Lab<br/>levels 1-2 scorecard"]
  F --> I
  G --> I
  H --> J["Dashboard + API + reports"]
  I --> J
```

## Repository Layout

- `src/matrisk_ai/`: project package modules.
- `data/raw/`: DS1-DS6 CSV files plus DVC metadata.
- `data/processed/`: engineered features and risk scores.
- `artifacts/`: metrics, validation reports, ablation tables, and scorecards.
- `app/streamlit_app.py`: five-page dashboard plus MatRisk Lab page.
- `api/main.py`: FastAPI endpoints.
- `tests/`: unit and integration tests.
- `docs/`: API documentation and submission checklist.
- `reports/technical_report.md`: technical report with literature references.

## Quick Start

```bash
python -m pip install -e ".[dev]"
python -m matrisk_ai.cli
python -m pytest
```

Launch services:

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
streamlit run app/streamlit_app.py
```

Docker:

```bash
docker compose up --build
```

## Implemented Deliverables

1. Full GitHub-style repository structure with CI, Docker, data, notebooks, docs, tests, and app/API entry points.
2. Data validation for material physics constraints, bridge plausibility, and time-series ordering.
3. Material feature pipeline with compositional descriptors and elastic consistency diagnostics.
4. Commodity feature and cross-domain fusion pipeline joining DS2 and DS4 by `(date, commodity)`.
5. Explainable material property models with metrics and feature importance.
6. Commodity ablation study comparing traditional, material, cross-domain, and full model signals.
7. Infrastructure RUL, PD/LGD/EAD/EL credit conversion.
8. Insurance catastrophe aggregate loss simulation with VaR and TVaR at 99.5%.
9. ESG carbon savings and green-bond eligibility scoring.
10. Cost-constrained inverse material design.
11. MatRisk Lab Campaign Mode levels 1-2 with 1000-point scorecard.
12. Five-page Streamlit dashboard matching the brief sections.
13. FastAPI service for pipeline execution and project outputs.
14. Technical report and API documentation.

## Results

Run `python -m matrisk_ai.cli` to refresh:

- `artifacts/executive_summary.json`
- `artifacts/material_validation_report.csv`
- `artifacts/material_model_metrics.csv`
- `artifacts/commodity_ablation.csv`
- `artifacts/inverse_design_candidates.csv`
- `artifacts/esg_scores.csv`
- `artifacts/matrisk_lab_scorecard.csv`

## Data Leakage Controls

Financial features are computed per commodity using past rolling windows and a forward 21-day label. Material modelling uses an ordered train-test split for repeatability, and the project documents chemical-system grouped validation as the preferred control for larger material datasets.

## Model Scope

The modelling layer uses explainable ridge regression and deterministic risk formulas so that the complete workflow can be executed and audited end to end. The repository also includes the integration points required for CGNN, PINN, WGAN-GP, and DeepSurv modules referenced in the project brief.

## Submission Notes

Before transfer to `ZethetaIntern`, verify CI is green, Docker starts, `artifacts/` are regenerated, no `.env` or personal credentials are committed, and the final tag is created:

```bash
git tag -a v1.0 -m "MatRisk AI v1.0 Final Submission"
```
