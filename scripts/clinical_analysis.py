"""Validation-selected policies, fixed-scale bootstrap and final evaluation."""

import argparse

if __package__:
    from .common import C, save_figure, save_json, save_table, wdbc
else:
    from common import C, save_figure, save_json, save_table, wdbc

import numpy as np
from matplotlib import pyplot as plt

from logreg import metrics as met
from logreg.model import LogisticRegression


def policies(y: np.ndarray, p: np.ndarray, ratio: float) -> tuple:
    """Highest threshold meeting sensitivity; minimum expected cost (ties: highest)."""
    if not np.isfinite(ratio) or ratio <= 0:
        raise ValueError("FN cost must be finite and positive")
    t, fp_rate, sens, _ = met.curves(y, p)
    t[0] = np.nextafter(p.max(), np.inf)
    npos = int(y.sum())
    costs = (ratio * np.rint((1 - sens) * npos) + np.rint(fp_rate * (len(y) - npos))) / len(y)
    return float(t[np.flatnonzero(sens >= 0.95)[0]]), float(t[np.argmin(costs)]), t, costs


def performance(y: np.ndarray, p: np.ndarray, t: float, ratio: float) -> dict:
    pred = p >= t
    tn, fp, fn, tp = map(int, met.confusion_matrix(y, pred).ravel())
    return dict(
        threshold=t,
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        sensitivity=met.recall(y, pred),
        specificity=met.specificity(y, pred),
        accuracy=met.accuracy(y, pred),
        expected_cost=(ratio * fn + fp) / len(y),
    )


def summary(y: np.ndarray, p: np.ndarray) -> dict:
    return dict(
        auc=met.roc_auc(y, p),
        pr_auc=met.pr_auc(y, p),
        brier=met.brier(y, p),
        log_loss=met.log_loss(y, p),
        accuracy=met.accuracy(y, p >= 0.5),
    )


def bootstrap(
    X: np.ndarray, y: np.ndarray, names: list, model: LogisticRegression, prefix: str
) -> None:
    """Stratified case bootstrap; slopes always refer to the original training SD."""
    rng = np.random.default_rng(42)
    classes = [np.flatnonzero(y == k) for k in (0, 1)]
    slopes = np.empty((1000, X.shape[1]))
    for i in range(len(slopes)):
        ix = np.concatenate([rng.choice(ids, len(ids), replace=True) for ids in classes])
        # Frequency weights are exactly equivalent to resampling rows.
        fitted = LogisticRegression(l2=model.l2).fit(X, y, np.bincount(ix, minlength=len(y)))
        if not fitted.converged_:
            raise RuntimeError(f"Bootstrap fit {i} failed to converge")
        slopes[i] = fitted.coef_
    lo, hi = np.exp(np.percentile(slopes, [2.5, 97.5], axis=0))
    save_table(
        prefix + "odds_ratios.csv",
        [
            dict(feature=name, odds_ratio=np.exp(beta), lower95=a, upper95=b)
            for name, beta, a, b in zip(names, model.coef_, lo, hi)
        ],
    )


def analyze(
    parts: tuple, names: list, model: LogisticRegression, ratio: float, prefix: str = ""
) -> dict:
    (X, y), (V, v), (T, test) = parts
    pv = model.predict_proba(V)[:, 1]
    clinical, cost_t, ts, costs = policies(v, pv, ratio)
    bootstrap(X, y, names, model, prefix)
    p = model.predict_proba(T)[:, 1]
    report = dict(fn_cost=ratio, sizes=[len(y), len(v), len(test)], test=summary(test, p))
    for key, lab, prob in (("validation", v, pv), ("held_out", test, p)):
        report[key] = {
            name: performance(lab, prob, t, ratio)
            for name, t in (("default", 0.5), ("sensitivity", clinical), ("cost", cost_t))
        }
    save_json(prefix + "clinical.json", report)
    fig, ax = plt.subplots()
    ax.step(ts[::-1], costs[::-1], where="pre")
    ax.axvline(cost_t, color="darkorange", label="Minimum cost")
    ax.set(
        xlabel="Decision threshold",
        ylabel="Cost per validation case",
        title=f"Validation cost (FN:FP = {ratio:g}:1)",
    )
    ax.legend()
    save_figure(fig, prefix + "cost.png")
    fig, ax = plt.subplots()
    freq, mean = met.calibration_curve(test, p)
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.plot(mean, freq, "o-", color="teal")
    ax.set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel="Mean predicted risk",
        ylabel="Observed positive fraction",
        title=f"Test reliability | Brier {report['test']['brier']:.4f}",
    )
    save_figure(fig, prefix + "calibration.png")
    return report


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fn-cost", type=float, default=5.0)
    return parser.parse_args()


if __name__ == "__main__":
    args = arguments()
    parts, names = wdbc()
    X, y = parts[0]
    analyze(parts, names, LogisticRegression(l2=1 / (C * len(y))).fit(X, y), args.fn_cost)
