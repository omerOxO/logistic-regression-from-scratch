"""Render the full-model diagnostics and two independently refitted boundaries."""

from .common import C, save_figure, save_table
from .clinical_analysis import summary
from .compare_sklearn import reference

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from logreg.metrics import curves
from logreg.model import LogisticRegression
from logreg.plotting import mesh, pca_axes


def figures(parts: tuple, names: list, models: dict, threshold: float) -> None:
    (X, y), _, (T, test) = parts
    full = models["newton"]
    fig, ax = plt.subplots()
    for name, m in models.items():
        ax.plot(np.arange(len(m.loss_history_)) + 1, m.loss_history_, label=name)
    ax.set(
        xscale="log",
        xlabel="Epoch + 1",
        ylabel="Penalized training loss",
        title="Optimizer convergence",
    )
    ax.legend()
    save_figure(fig, "loss.png")
    p = full.predict_proba(T)[:, 1]
    _, fpr, rec, pr = curves(test, p)
    fig, (a, b) = plt.subplots(1, 2, figsize=(8, 3.8))
    a.plot(fpr, rec)
    a.plot([0, 1], [0, 1], ":", color="gray")
    a.set(xlabel="False positive rate", ylabel="Sensitivity", title="ROC")
    b.plot(rec, pr)
    b.axhline(test.mean(), linestyle=":", color="gray")
    b.set(xlabel="Recall", ylabel="Precision", title="Precision–recall")
    save_figure(fig, "roc_pr.png")
    top = np.argsort(-abs(full.coef_))[:2]
    axes = pca_axes(X)
    rows = [dict(model="full", **summary(test, p))]
    for key, train, hold, labels in (
        ("features", X[:, top], T[:, top], [names[i] + " (SD)" for i in top]),
        (
            "pca",
            (X - X.mean(0)) @ axes,
            (T - X.mean(0)) @ axes,
            ["Principal component 1", "Principal component 2"],
        ),
    ):
        m = LogisticRegression(l2=1 / (C * len(y))).fit(train, y)
        ref = reference(train, y)
        pred = m.predict_proba(hold)[:, 1]
        rows.append(dict(model=key, **summary(test, pred)))
        xx, yy, grid = mesh(np.vstack((train, hold)))
        z = m.predict_proba(grid)[:, 1].reshape(xx.shape)
        fig, ax = plt.subplots(figsize=(8.2, 5.4))
        fill = ax.contourf(xx, yy, z, np.linspace(0, 1, 21), cmap="RdBu_r", alpha=0.65)
        fig.colorbar(fill, ax=ax, label="Estimated probability of malignancy")
        ax.contour(xx, yy, z, [0.5], colors="black", linewidths=3)
        ax.contour(xx, yy, z, [threshold], colors="darkgreen", linewidths=2)
        ax.contour(
            xx,
            yy,
            ref.predict_proba(grid)[:, 1].reshape(xx.shape),
            [0.5],
            colors="gold",
            linestyles="--",
            linewidths=1.5,
        )
        for pts, truth, mark, label in ((train, y, "o", "Train"), (hold, test, "^", "Test")):
            ax.scatter(
                *pts.T,
                c=np.where(truth, "#ac2532", "#285089"),
                edgecolors="white",
                linewidths=0.35,
                s=20,
                marker=mark,
                label=label,
            )
            wrong = (m.predict_proba(pts)[:, 1] >= threshold) != truth
            ax.scatter(*pts[wrong].T, facecolors="none", edgecolors="black", s=56, linewidths=0.8)
        handles = ax.get_legend_handles_labels()[0] + [
            Line2D([], [], color=color, ls=ls, label=label)
            for color, ls, label in (
                ("black", "-", "NumPy 0.50"),
                ("gold", "--", "sklearn 0.50"),
                ("darkgreen", "-", f"Clinical {threshold:.3f}"),
            )
        ]
        ax.legend(handles=handles, fontsize=8)
        ax.set(
            xlabel=labels[0],
            ylabel=labels[1],
            title="Two-feature refit | red: malignant, blue: benign\nRings mark errors at the full model’s clinical threshold",
        )
        save_figure(fig, "boundary_" + key + ".png")
    save_table("dimension_comparison.csv", rows)
