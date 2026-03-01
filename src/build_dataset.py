import os
import numpy as np
import pandas as pd
from sklearn.datasets import load_digits

from src.operator_blur import build_blur_matrix
from src.tikhonov import oracle_alpha_by_grid, alpha_grid
from src.features import spectral_features_from_singular_values, observation_features


def _sigma_key(sigma):
    return float(np.round(float(sigma), 6))


def build_alpha_dataset(
    n_samples=1500,
    noise_sigmas=(0.01, 0.03, 0.05, 0.08, 0.10),
    blur_sigmas=(0.6, 1.0, 1.4),
    seed=42,
    out_csv="results/alpha_dataset.csv",
):
    rng = np.random.default_rng(int(seed))

    digits = load_digits()
    images = digits.images.astype(float)
    images /= float(images.max())

    alphas = alpha_grid()

    blur_sigmas = [float(s) for s in blur_sigmas]
    if len(blur_sigmas) < 1:
        raise ValueError("blur_sigmas must contain at least one value")

    cache = {}
    for bs in blur_sigmas:
        key = _sigma_key(bs)
        if key in cache:
            continue
        A = build_blur_matrix(h=8, w=8, ksize=5, sigma=float(bs), boundary="reflect")
        U, s, Vt = np.linalg.svd(A, full_matrices=False)
        cache[key] = {
            "A": A,
            "svd_cache": (U, s, Vt),
            "spec_feat": spectral_features_from_singular_values(s),
            "blur_sigma": float(bs),
        }

    rows = []
    n_imgs = int(images.shape[0])

    for _ in range(int(n_samples)):
        idx = int(rng.integers(0, n_imgs))
        x_true = images[idx].reshape(-1)

        bs = float(rng.choice(blur_sigmas))
        entry = cache[_sigma_key(bs)]
        A = entry["A"]
        svd_cache = entry["svd_cache"]
        spec_feat = entry["spec_feat"]

        y_clean = A.dot(x_true)

        ns = float(rng.choice(noise_sigmas))
        y = y_clean + ns * rng.standard_normal(size=y_clean.shape)

        alpha_star, _ = oracle_alpha_by_grid(A, y, x_true, alphas=alphas, svd_cache=svd_cache)

        feat = {}
        feat.update(spec_feat)
        feat.update(observation_features(y))
        feat["noise_sigma"] = ns
        feat["blur_sigma"] = float(entry["blur_sigma"])
        feat["log_alpha_star"] = float(np.log(float(alpha_star)))

        rows.append(feat)

    df = pd.DataFrame(rows)

    out_dir = os.path.dirname(out_csv) or "."
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df
