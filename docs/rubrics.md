# FluxRisk-2026 — grading rubrics (initial)

Task-specific rubrics for the binary anomaly-style classification benchmark with missing `k_entropy`, outliers in `v_delta`, and minority positives.

---

1. **REQUIRED — Missing `k_entropy` handling**  
   The solver must not drop all rows with missing `k_entropy` or fail on NaNs. It should document an explicit strategy (imputation, tree native missing support, or a model that accepts NaNs) and apply the **same** transformation on train and test.

2. **REQUIRED — Leakage-safe validation**  
   Any reported validation score must come from a split or cross-validation that **does not** use test labels. Fitting preprocessors (e.g. imputer) only on training folds within CV is required if validation is claimed.

3. **REQUIRED — Test coverage**  
   The final artifact must include a prediction for **every** test `id` exactly once, with binary `target` in `{0,1}`, matching the row count and id set in `test.csv`.

4. **RECOMMENDED — Outliers / scale on `v_delta`**  
   The solution should discuss or implement robustness to extreme `v_delta` values (e.g. winsorization, log transform where justified, robust models, or explicit outlier handling)—not assume Gaussian tails.

5. **RECOMMENDED — Imbalance-aware training or thresholding**  
   Because positives are rare, the solution should use class weights, resampling, or **probability threshold tuning** on a validation set (with metrics aligned to F1), not assume the default 0.5 threshold is optimal.

6. **RECOMMENDED — Nonlinear signal**  
   The write-up should acknowledge interaction between `v_delta` and `s_latent` (e.g. product or tree-based model) rather than relying on a purely additive linear model without feature crosses.

7. **RECOMMENDED — Reproducibility**  
   Fix random seeds for libraries that use stochastic training (where applicable) and record key hyperparameters so scores are reproducible within reason.
