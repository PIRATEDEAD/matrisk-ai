"""Data loading helpers for the MatRisk AI datasets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


RAW_FILES = {
    "materials": "DS1_material_properties_5500.csv",
    "commodities": "DS2_commodity_prices_10yr.csv",
    "bridges": "DS3_infrastructure_bridges_5000.csv",
    "crossdomain": "DS4_crossdomain_features_daily.csv",
    "element_prices": "DS5_element_prices_monthly.csv",
    "failures": "DS6_historical_failures_2000.csv",
}


@dataclass(frozen=True)
class DatasetBundle:
    """Container for all raw MatRisk datasets."""

    materials: pd.DataFrame
    commodities: pd.DataFrame
    bridges: pd.DataFrame
    crossdomain: pd.DataFrame
    element_prices: pd.DataFrame
    failures: pd.DataFrame


def project_root() -> Path:
    """Return the repository root when called from source or installed package."""

    return Path(__file__).resolve().parents[2]


def raw_data_dir(root: Path | None = None) -> Path:
    """Return the raw data directory."""

    return (root or project_root()) / "data" / "raw"


def load_csv(name: str, root: Path | None = None) -> pd.DataFrame:
    """Load one named dataset.

    Args:
        name: One of ``RAW_FILES`` keys.
        root: Optional project root.

    Raises:
        KeyError: If ``name`` is not a known dataset.
        FileNotFoundError: If the raw CSV is missing.
    """

    if name not in RAW_FILES:
        raise KeyError(f"Unknown dataset: {name}")
    path = raw_data_dir(root) / RAW_FILES[name]
    if not path.exists():
        raise FileNotFoundError(f"Missing required dataset: {path}")

    date_cols = {
        "commodities": ["date"],
        "crossdomain": ["date"],
        "element_prices": ["date"],
        "bridges": ["last_inspection_date"],
    }.get(name)
    return pd.read_csv(path, parse_dates=date_cols)


def load_bundle(root: Path | None = None) -> DatasetBundle:
    """Load all project datasets into memory."""

    return DatasetBundle(**{name: load_csv(name, root) for name in RAW_FILES})


def dataset_inventory(root: Path | None = None) -> pd.DataFrame:
    """Return row, column, and disk-size metadata for the raw datasets."""

    rows = []
    for name, filename in RAW_FILES.items():
        path = raw_data_dir(root) / filename
        frame = load_csv(name, root)
        rows.append(
            {
                "dataset": name,
                "file": filename,
                "rows": int(frame.shape[0]),
                "columns": int(frame.shape[1]),
                "size_mb": round(path.stat().st_size / 1_000_000, 3),
            }
        )
    return pd.DataFrame(rows)
