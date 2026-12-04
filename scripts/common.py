"""Experiment data and artifact I/O. Run scripts from any directory."""

import csv
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np  # noqa: E402
from sklearn.datasets import load_breast_cancer  # noqa: E402

from logreg.data import stratified_split  # noqa: E402
from logreg.preprocessing import Preprocessor  # noqa: E402

C = 0.05


def prepare(X: np.ndarray, y: np.ndarray, missing: tuple = ()) -> tuple:
    """Split raw rows before estimating any transformation."""
    train, val, test = stratified_split(y)
    transform = Preprocessor(X[train], missing)
    return tuple((transform.transform(X[ix]), y[ix]) for ix in (train, val, test))


def wdbc() -> tuple:
    data = load_breast_cancer()
    return prepare(data.data, 1.0 - data.target), data.feature_names


def pima() -> tuple | None:
    path = ROOT / "data/pima.csv"
    if not path.exists():
        print("Skipping Pima: data/pima.csv is absent.")
        return None
    records = np.genfromtxt(path, delimiter=",", names=True, encoding="utf-8-sig")
    names = list(records.dtype.names)
    names.remove("Outcome")
    missing = tuple(
        names.index(k) for k in ("Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI")
    )
    X = np.column_stack([records[k] for k in names])
    return prepare(X, records["Outcome"], missing), names + [names[i] + " missing" for i in missing]


def save_table(name: str, rows: list[dict]) -> None:
    path = ROOT / "results" / name
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_json(name: str, data: dict) -> None:
    path = ROOT / "results" / name
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_figure(fig, name: str) -> None:
    from matplotlib import pyplot as plt

    path = ROOT / "figures" / name
    path.parent.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=145, bbox_inches="tight")
    plt.close(fig)
