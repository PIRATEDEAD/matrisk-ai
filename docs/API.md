# API Documentation

## Package Modules

### `matrisk_ai.data`

Loads the six project datasets and returns an inventory table. Public functions:

- `load_csv(name, root=None)`: loads one named CSV.
- `load_bundle(root=None)`: loads all datasets.
- `dataset_inventory(root=None)`: returns row, column, and file-size metadata.

### `matrisk_ai.validation`

Implements assignment-aligned validation:

- positive bulk/shear modulus,
- Poisson bounds,
- stable compounds with negative formation energy,
- elastic consistency,
- bridge condition and thickness checks.

### `matrisk_ai.features`

Builds formula descriptors, elastic diagnostics, point-in-time market features, cross-domain fusion variables, and bridge risk factors.

### `matrisk_ai.models`

Provides ridge-regression material property models with training, prediction, metrics, and feature-importance helpers.

### `matrisk_ai.finance`

Computes commodity signal backtests, Sharpe ratio, hit rate, drawdown, ablation variants, and bootstrap confidence intervals.

### `matrisk_ai.infrastructure`

Converts bridge condition and material degradation into RUL, PD, LGD, EAD, and expected loss.

### `matrisk_ai.inverse_design`

Generates cost-constrained candidate compositions using latest element prices.

### `matrisk_ai.simulator`

Implements MatRisk Lab Campaign Mode levels 1-2 and the 1000-point scorecard categories from the brief.

## HTTP API

Run:

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Endpoints:

- `GET /health`
- `POST /run-pipeline`
- `GET /summary`
- `GET /infrastructure/top-risk?limit=10`
