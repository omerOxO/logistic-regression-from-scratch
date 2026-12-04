"""Training-only experiments on separation, conditioning and regularization."""

if __package__:
    from .common import save_figure, save_table
else:
    from common import save_figure, save_table

import numpy as np
from matplotlib import pyplot as plt
from sklearn.datasets import load_breast_cancer

from logreg.data import stratified_split
from logreg.model import LogisticRegression


def experiments() -> None:
    data = load_breast_cancer()
    ids = stratified_split(data.target)[0]
    raw, y = data.data[ids], 1.0 - data.target[ids]
    X = (raw - raw.mean(0)) / raw.std(0)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 4))
    rows = []
    for name, design, rate in (
        ("standardized", X, 0.1),
        ("raw", raw, 0.1),
        ("too slow", X, 1e-5),
        ("too fast", X, 35.0),
    ):
        m = LogisticRegression("gd", l2=0.1, learning_rate=rate, max_iter=120).fit(design, y)
        a.semilogy(m.loss_history_, label=name)
        rows.append(
            dict(
                experiment=name,
                epochs=120,
                loss=m.loss_history_[-1],
                weight_norm=np.linalg.norm(m.coef_),
            )
        )
    a.set(xlabel="Epoch", ylabel="Training loss (log scale)", title="Scaling and step size")
    a.legend()
    s = np.r_[np.linspace(-2, -1, 60), np.linspace(1, 2, 60)][:, None]
    for epochs in (10, 100, 1000, 10000):
        m = LogisticRegression("gd", learning_rate=0.2, max_iter=epochs).fit(
            s, (s[:, 0] > 0).astype(float)
        )
        rows.append(
            dict(
                experiment="separable",
                epochs=epochs,
                loss=m.loss_history_[-1],
                weight_norm=np.linalg.norm(m.coef_),
            )
        )
    sep = rows[-4:]
    b.semilogx([r["epochs"] for r in sep], [r["weight_norm"] for r in sep], "o-")
    b.set(xlabel="Epoch", ylabel="Coefficient norm", title="Unpenalized separable sample")
    save_figure(fig, "failure_modes.png")
    save_table("failures.csv", rows)
    path = []
    for l2 in np.logspace(-5, 1, 24):
        m = LogisticRegression(l2=l2).fit(X, y)
        path.append({"lambda": l2, **dict(zip(data.feature_names, m.coef_))})
    save_table("coefficient_path.csv", path)
    fig, ax = plt.subplots()
    ax.semilogx([r["lambda"] for r in path], [[r[k] for k in data.feature_names] for r in path])
    ax.set(
        xlabel="L2 penalty",
        ylabel="Standardized coefficient",
        title="WDBC coefficient paths (30 features)",
    )
    save_figure(fig, "coefficient_path.png")
    cols = [list(data.feature_names).index(k) for k in ("mean radius", "worst radius")]
    rng = np.random.default_rng(42)
    draws = rng.integers(len(y), size=(100, len(y)))
    rows = []
    for l2 in (0.0, 0.1):
        coefs = np.array(
            [LogisticRegression(l2=l2).fit(X[ix][:, cols], y[ix]).coef_ for ix in draws]
        )
        for j, col in enumerate(cols):
            rows.append(
                dict(
                    feature=data.feature_names[col],
                    l2=l2,
                    bootstrap_sd=coefs[:, j].std(ddof=1),
                    correlation=np.corrcoef(X[:, cols].T)[0, 1],
                )
            )
    save_table("correlated.csv", rows)


if __name__ == "__main__":
    experiments()
