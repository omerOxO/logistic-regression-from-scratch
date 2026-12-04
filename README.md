# Logistic Regression from Scratch (NumPy) for Clinical Binary Classification

Can a logistic classifier distinguish malignant from benign breast masses using 30 measurements of cell nuclei? This project uses scikit-learn's bundled Wisconsin Diagnostic Breast Cancer (WDBC) data. Malignancy is the positive class. On 113 held-out cases the NumPy model missed three malignancies at the default cutoff and two at the validation-selected cutoff. Neither cutoff produced a false positive on this split.

## Reproduce the experiment

Use Python 3.14 and the pinned packages in `requirements.txt`. In an activated virtual environment with those packages installed, run from the repository root:

```sh
make test
make all
python -m ruff check src scripts tests
```

An offline install from a wheel directory uses `python -m pip install --no-index --find-links WHEEL_DIRECTORY -r requirements.txt`. The experiments read local data. On Windows the Makefile also works with `nmake all`. The equivalent commands without Make are `python -m pytest -q` followed by `python scripts/run_all.py`. To change the false-negative cost, run `python scripts/run_all.py --fn-cost 10`. This regenerates the artifacts for a 10:1 cost ratio.

## Model and numerical checks

For a design matrix of shape (n, d), let z = Xw + b and p = sigmoid(z). The normalized effective weight q is proportional to sample weight times class weight. Its default is 1/n. The loss is the weighted sum of softplus(z) − yz plus λ‖w‖²/2. For binary labels, softplus((1 − 2y)z) evaluates the same data loss without cancellation. The sigmoid exponentiates only nonpositive values.

The slope gradient is Xᵀ[q ⊙ (p − y)] + λw. The intercept gradient is the sum of q ⊙ (p − y). With a column of ones appended to X to give A, the joint Hessian is Aᵀ diag(q ⊙ p ⊙ (1 − p)) A + λ diag(1,…,1,0). Newton uses this curvature and backtracking. Batch gradient descent, shuffled mini-batch SGD with SVRG variance reduction, and momentum (0.9) optimize the same objective. Convergence uses the maximum absolute full-gradient component. History includes initialization and each completed epoch.

Every slope and the intercept are checked with centered differences at h = 10⁻⁵. The Hessian is checked entrywise by differencing the analytical gradient. Tests enforce |analytic − numeric| / max(|analytic|, |numeric|, 10⁻¹²) < 10⁻⁶ for random, regularized, weighted and standardized real data. The largest measured relative errors were 6.25 × 10⁻¹⁰ for the gradient and 1.61 × 10⁻⁸ for the Hessian. Reversing the intercept gradient produced a relative error of 2.00 and failed the check. Tests also cover extreme logits, combined sample/class weights, train-only preprocessing, tied scores, calibration bins and sklearn metric parity. [Measured derivative errors](results/derivatives.json)

## Assumptions and split

- Seed 42 controls stratification, shuffling and bootstrap draws. Per-class rounding gives 341 training, 115 validation and 113 test cases. Means and population SDs come from training. Constant columns use scale one.
- C = 0.05 is fixed across solvers. With unit weights λ = 1/(C × 341). For weighted parity replace 341 with the sum of effective weights. The intercept is unpenalized.
- Choose the highest observed validation cutoff reaching 95% sensitivity. The cost policy separately minimizes (5 × FN + FP)/n, breaking ties toward the highest cutoff. Both classify a score equal to the cutoff as positive.
- If provided, `data/pima.csv` needs a header including Outcome, Glucose, BloodPressure, SkinThickness, Insulin and BMI. Outcome 1 denotes diabetes. Zero denotes missing in those five measurements. The training median fills each feature and each of the five receives a missingness flag before standardization. Pima outputs have their own filename prefix.
- PR-AUC uses trapezoidal integration. The calibration diagram uses ten equal-width bins and omits empty bins.

## Results

| Model on held-out WDBC | Accuracy at 0.5 | ROC-AUC | PR-AUC | Log-loss | Brier |
|---|---:|---:|---:|---:|---:|
| Full NumPy Newton | 0.97345 | 1.00000 | 1.00000 | 0.11505 | 0.02671 |
| Full sklearn L-BFGS | 0.97345 | 1.00000 | 1.00000 | 0.11505 | 0.02671 |
| Two largest absolute coefficients | 0.94690 | 0.99430 | 0.99117 | 0.22193 | 0.05680 |
| Two principal components | 0.94690 | 0.99631 | 0.99501 | 0.13379 | 0.03436 |

The full model ranked every malignant test case above every benign one. A fixed threshold can still miss malignancies. At the clinical threshold of **0.44234**, validation sensitivity rose from 40/43 to 41/43 (95.35%) while specificity stayed at 72/72. Test sensitivity rose from 39/42 to 40/42 (95.24%) with specificity unchanged at 71/71. The observed specificity cost was zero percentage points on each split. The 5:1 policy selected the same threshold, reducing test cost from 15/113 to 10/113 units per case. [Policy counts and costs](results/clinical.json) · [Test comparison](results/test_comparison.csv)

Against sklearn L-BFGS (tolerance 10⁻¹⁰, 10,000 iteration cap), Newton's maximum coefficient difference was 3.32 × 10⁻⁸, its intercept difference was 8.50 × 10⁻⁹ and its maximum validation probability difference was 2.03 × 10⁻⁸. All four optimizers achieved validation accuracy 0.97391 and ROC-AUC 0.98450. [Per-solver parity table](results/parity.csv)

## Interpreting the refits

The largest absolute standardized coefficients were for worst radius and worst concave points. Holding other measurements fixed, one training SD higher worst radius multiplied estimated malignancy odds by **1.44** (bootstrap 95% interval 1.38–1.49). For worst concave points the odds ratio was **1.43** (1.34–1.54). Intervals are percentile intervals from 1,000 stratified training-row resamples, refitting the penalized model on the original training scale. They describe sampling variability conditional on the split, class counts, scale and penalty. Correlated measurements limit individual interpretation. [All 30 odds ratios and intervals](results/odds_ratios.csv)

Both two-dimensional refits were weaker than the full model on held-out accuracy, log-loss and AUC. The first refits using the two selected training columns. The second refits using the first two training-SVD scores. Both use the full model's clinical cutoff for comparison. The dashed sklearn contour overlaps the NumPy 0.5 contour.

![Boundary using worst radius and worst concave points](figures/boundary_features.png)

![Boundary in training PCA coordinates](figures/boundary_pca.png)

[Optimizer loss curves](figures/loss.png) · [ROC and precision–recall curves](figures/roc_pr.png) · [Test reliability](figures/calibration.png) · [Validation expected cost](figures/cost.png)

## Failure experiments

On perfectly separable synthetic data, unregularized GD increased the coefficient norm from 0.96 at epoch 10 to 6.14 at epoch 10,000 as the loss kept falling. Scaling a separating direction indefinitely drives the loss toward zero. On WDBC, 120 GD steps at rate 0.1 ended at loss 0.193 with standardization and 2,938 without it. A rate of 0.00001 made little progress (loss 0.691), while 35 drove the loss above 10⁹⁷. [Learning curves](figures/failure_modes.png) · [Measurements](results/failures.csv)

Mean and worst radius had training correlation 0.9704. Across 100 paired bootstrap refits, λ = 0.1 reduced their coefficient SDs from 1.774 and 2.160 to 0.042 and 0.023. The 30-feature sweep traces shrinkage from λ = 10⁻⁵ to 10. [Coefficient paths](figures/coefficient_path.png) · [Correlated-feature results](results/correlated.csv)

## Limitations

This retrospective single-dataset experiment has only 42 malignant test cases. One case changes measured test sensitivity by 2.38 percentage points. A different prevalence or clinical setting can change calibration, predictive values and the consequences of a threshold. The cost ratio is illustrative. The intervals describe penalized associations and have no causal interpretation. This project is **not a medical device**.

