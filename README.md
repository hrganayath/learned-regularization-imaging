# Learned Regularization for Ill-Posed Image Reconstruction (Mixed Operators)

This project learns a **data-driven rule to select the Tikhonov regularization parameter** $\alpha$ for linear inverse problems when the **forward operator varies per sample** and thus the **conditioning changes**.

We consider
$$
y = A(\sigma_{\text{blur}})\,x + \varepsilon,
$$
where $x$ is a clean image, $A(\sigma_{\text{blur}})$ is a blur operator (blur strength sampled per observation), and $\varepsilon$ is additive Gaussian noise.

Reconstruction uses Tikhonov regularization:
$$
x_\alpha = \arg\min_x \|Ax-y\|_2^2 + \alpha\|x\|_2^2.
$$

Core question: **How should $\alpha$ be chosen when both noise level and operator conditioning vary?**

---

## Why this matters

Ill-posed problems amplify noise through small singular values of $A$. The parameter $\alpha$ directly controls the stability–accuracy tradeoff:
- larger $\alpha$: more stability, more bias (oversmoothing)
- smaller $\alpha$: less bias, more noise amplification

When $A$ changes across samples, a single global $\alpha$ is generally a weak baseline.

---

## Approach (learning the oracle)

For each sample:
1. Sample $x$, blur strength $\sigma_{\text{blur}}$, and noise level $\sigma_{\text{noise}}$
2. Form $y = A(\sigma_{\text{blur}})x + \varepsilon$
3. Compute **oracle** $\alpha^\*$ by grid search minimizing reconstruction MSE
4. Extract inexpensive features:
   - spectral/conditioning features from singular values of $A(\sigma_{\text{blur}})$
   - observation features from $y$ (mean/std/norm)
   - `noise_sigma` and `blur_sigma`
5. Train a regressor to predict `log(alpha*)`

At inference:
- predict $\hat\alpha$ per sample
- reconstruct using $\hat\alpha$
- compare to strong baselines

---

## Baselines and evaluation

We compare three strategies under **mixed operators**:
- **Global alpha (fixed):** best single $\alpha$ on a mixed-operator validation set, then applied to all test samples
- **ML alpha (per sample):** $\hat\alpha$ predicted from features (includes `blur_sigma`)
- **Oracle alpha (per sample):** grid-search upper bound (uses ground-truth $x$)

Evaluation is implemented correctly for mixed operators by grouping samples by `blur_sigma` and using the matching cached SVD per operator.

---

## Technical highlights

- SVD-based Tikhonov solver
- SVD caching per operator $A(\sigma_{\text{blur}})$ for fast oracle search and reconstruction
- Mixed-operator evaluation (matched operator/SVD for each sample)
- Minimal, reproducible scripts and outputs

---

## Project structure

```text
src/
  operator_blur.py
  tikhonov.py
  features.py
  build_dataset.py
  learn_alpha.py
  reconstruct_eval.py
make_dataset.py
train_alpha.py
eval_recon.py
smoke_test.py
results/
```

---

## How to run

```bash
python3 smoke_test.py
python3 make_dataset.py
python3 train_alpha.py
python3 eval_recon.py
```

Outputs:
- `results/alpha_dataset.csv`
- `results/ml_metrics.csv`
- `results/recon_metrics.csv`
- `results/figures/pred_vs_true_*.png`
- `results/figures/recon_panel_*.png`

---

## Author

Hari Rajagopal  
M.Sc. Computational Mathematics  
Focus: Numerical Linear Algebra, Inverse Problems, Stability / Conditioning, SVD-based methods
