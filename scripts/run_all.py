"""Regenerate every artifact with a single seeded run."""

from common import ROOT, C, pima, save_json, save_table, wdbc
import sys

sys.path.insert(0, str(ROOT))

from scripts.clinical_analysis import analyze, arguments, summary  # noqa: E402
from scripts.compare_sklearn import compare, reference  # noqa: E402
from scripts.failure_modes import experiments  # noqa: E402
from scripts.figures import figures  # noqa: E402
from tests.test_gradients import errors  # noqa: E402
from logreg.model import LogisticRegression  # noqa: E402


def run(ratio: float) -> None:
    parts, names = wdbc()
    models, _ = compare(parts)
    report = analyze(parts, names, models["newton"], ratio)
    figures(parts, names, models, report["validation"]["sensitivity"]["threshold"])
    X, y = parts[0]
    T, test = parts[2]
    ref = reference(X, y)
    save_table(
        "test_comparison.csv",
        [
            dict(model=k, **summary(test, m.predict_proba(T)[:, 1]))
            for k, m in (("newton", models["newton"]), ("sklearn", ref))
        ],
    )
    experiments()
    save_json(
        "derivatives.json",
        {
            k: dict(zip(("gradient", "hessian"), errors(k)))
            for k in ("random", "regularized", "weighted", "real")
        }
        | {"mutant_gradient": errors("weighted", True)[0]},
    )
    optional = pima()
    if optional:
        splits, features = optional
        X, y = splits[0]
        analyze(
            splits,
            features,
            LogisticRegression(l2=1 / (C * len(y))).fit(X, y),
            ratio,
            prefix="pima_",
        )
    print("WDBC held-out metrics:", report["test"])


if __name__ == "__main__":
    run(arguments().fn_cost)
