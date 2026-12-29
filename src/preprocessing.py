"""Shared data loading and preprocessing for the whole team.

Target: diagnosis = 1 (malignant), 0 (benign).
"""
from pathlib import Path

import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
TARGET = "diagnosis"
DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def load_data() -> pd.DataFrame:
    """Return all 569 samples: 30 features plus the target."""
    raw = load_breast_cancer(as_frame=True)
    df = raw.data.copy()
    df.columns = [c.replace(" ", "_") for c in df.columns]
    # scikit-learn uses 0 = malignant. Flip it so recall measures malignant cases.
    df[TARGET] = (raw.target == 0).astype(int)
    return df


def get_data():
    """Return X_train, X_test, y_train, y_test (stratified 80/20, unscaled)."""
    df = load_data()
    X, y = df.drop(columns=TARGET), df[TARGET]
    return train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )


def make_pipeline(model) -> Pipeline:
    """Put scaling in front of a model, so it is fitted on training folds only."""
    return Pipeline([("scaler", StandardScaler()), ("model", model)])


def get_cv() -> StratifiedKFold:
    """The same 5 folds for everyone, so model scores are comparable."""
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def save_splits() -> None:
    """Write the unscaled train and test sets to data/."""
    X_train, X_test, y_train, y_test = get_data()
    DATA_DIR.mkdir(exist_ok=True)
    X_train.assign(**{TARGET: y_train}).to_csv(DATA_DIR / "train.csv", index=False)
    X_test.assign(**{TARGET: y_test}).to_csv(DATA_DIR / "test.csv", index=False)


if __name__ == "__main__":
    save_splits()
    print("Saved data/train.csv and data/test.csv")
