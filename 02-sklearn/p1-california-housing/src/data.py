"""Caricamento e split del dataset California Housing (censimento 1990, una riga per block group)."""

from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "california_housing.parquet"
TARGET = "MedHouseVal"  # valore mediano delle case del blocco, in centinaia di migliaia di dollari
TARGET_CAP = 5.0        # i valori oltre circa 500.000 $ sono stati troncati a 5.00001
SEED = 42


def load_housing() -> pd.DataFrame:
    """Legge il file locale; al primo avvio lo ottiene da scikit-learn (che lo tiene in cache)."""
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        fetch_california_housing(as_frame=True).frame.to_parquet(DATA_PATH, index=False)
    return pd.read_parquet(DATA_PATH)


def split(df: pd.DataFrame):
    """X_train, X_test, y_train, y_test (80/20, seed fisso)."""
    return train_test_split(df.drop(columns=TARGET), df[TARGET], test_size=0.2, random_state=SEED)
