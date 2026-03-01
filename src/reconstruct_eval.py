import os
import numpy as np
import pandas as pd
from sklearn.datasets import load_digits

from src.operator_blur import build_blur_matrix
from src.tikhonov import alpha_grid
from src.features import spectral_features_from_singular_values
from src.learn_alpha import FEATURE_COLS


def _sigma_key(sigma):
    return float(np.round(float(sigma), 6))


def _cache_get(cache, blur_sigma):
    key = _sigma_key(blur_sigma)
    if key in cache:
        return cache[key], key
    keys = np.asarray(list(cache.keys()), dtype=float)
    j = int(np.argmin(np.abs(keys - key)))
    nearest = float(keys[j])
    return cache[nearest], nearest


def build_feature_row(y, noise_sigma, blur_sigma, spec_feat):
    y = np.asarray(y, dtype=float)
    feat = {
        "y_mean": float(y.mean()),
        "y_std": float(y.std()),
        "y_norm": float(np.linalg.norm(y)),
        "noise_sigma": float(noise_sigma),
        "blur_sigma": float(blur_sigma),
    }
    feat.update(spec_feat)
    row = {c: float(feat[c]) for c in FEATURE_COLS}
    return pd.DataFrame([row], columns=FEATURE_COLS)


def _oracle_alpha_and_mse_batch(s, Vt, X_true, Uy, alphas):
    X_true = np.asarray(X_true, dtype=float)
    Uy = np.asarray(Uy, dtype=float)
    alphas = np.asarray(alphas, dtype=float)

    s = np.asarray(s, dtype=float)
    s2 = s * s

    filt = s[:, None] / (s2[:, None] + alphas[None, :])  # (r, m)
    Z = filt[:, :, None] * Uy[:, None, :]  # (r, m, n)
    X_all = np.tensordot(Vt.T, Z, axes=(1, 0))  # (n, m, n_samples)

    diff = X_all - X_true[:, None, :]
    mse_all = np.mean(diff * diff, axis=0)  # (m, n)

    j = np.argmin(mse_all, axis=0)  # (n,)
    idx = np.arange(X_true.shape[1], dtype=int)

    alpha_oracle = alphas[j]
    mse_best = mse_all[j, idx]
    return alpha_oracle, mse_best


def evaluate_recon(
    seed=42,
    n_samples=800,
    noise_sigmas=(0.01, 0.03, 0.05, 0.08, 0.10),
    blur_sigmas=(0.6, 1.0, 1.4),
    model=None,
    model_name="rf",
    out_csv="results/recon_metrics.csv",
):
    rng = np.random.default_rng(int(seed))

    digits = load_digits()
    images = digits.images.astype(float)
    images /= float(images.max())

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

    alphas = np.asarray(alpha_grid(), dtype=float)
    log_alpha_min = float(np.log(alphas.min()))
    log_alpha_max = float(np.log(alphas.max()))

    n_samples = int(n_samples)
    if n_samples < 2:
        raise ValueError("n_samples must be >= 2")

    n_val = max(1, int(0.2 * n_samples))
    n_test = max(1, n_samples - n_val)

    def sample_instance():
        idx = int(rng.integers(0, images.shape[0]))
        x_true = images[idx].reshape(-1)

        bs = float(rng.choice(blur_sigmas))
        entry, bs_key = _cache_get(cache, bs)

        y_clean = entry["A"].dot(x_true)
        ns = float(rng.choice(noise_sigmas))
        y_obs = y_clean + ns * rng.standard_normal(size=y_clean.shape)

        return x_true, y_obs, ns, bs_key

    val_set = [sample_instance() for _ in range(n_val)]
    test_set = [sample_instance() for _ in range(n_test)]

    def unpack(samples):
        X = np.stack([s[0] for s in samples], axis=0)  # (N, 64)
        Y = np.stack([s[1] for s in samples], axis=0)  # (N, 64)
        noise = np.asarray([s[2] for s in samples], dtype=float)
        bs_keys = np.asarray([s[3] for s in samples], dtype=float)
        return X, Y, noise, bs_keys

    X_val, Y_val, _noise_val, bs_val = unpack(val_set)
    X_test, Y_test, noise_test, bs_test = unpack(test_set)

    def group_indices(bs_keys):
        groups = {}
        for i, k in enumerate(bs_keys.tolist()):
            k = float(k)
            if k not in groups:
                groups[k] = []
            groups[k].append(i)
        return {k: np.asarray(v, dtype=int) for k, v in groups.items()}

    val_groups = group_indices(bs_val)
    test_groups = group_indices(bs_test)

    val_pre = {}
    for bs_key, idxs in val_groups.items():
        entry = cache[float(bs_key)]
        U, s, Vt = entry["svd_cache"]
        Yg = Y_val[idxs].T
        Xg = X_val[idxs].T
        Uy = U.T @ Yg
        val_pre[float(bs_key)] = (s, Vt, Uy, Xg)

    best_alpha = float(alphas[0])
    best_mse = float("inf")
    for a in alphas:
        a = float(a)
        total = 0.0
        for _bs_key, (s, Vt, Uy, Xg) in val_pre.items():
            s2 = s * s
            filt = s / (s2 + a)
            X_hat = Vt.T @ (filt[:, None] * Uy)
            diff = X_hat - Xg
            mse_vec = np.mean(diff * diff, axis=0)
            total += float(mse_vec.sum())
        mean_mse = total / float(n_val)
        if mean_mse < best_mse:
            best_mse = mean_mse
            best_alpha = a

    global_alpha = float(best_alpha)

    alpha_pred = np.full(n_test, global_alpha, dtype=float)
    if model is not None:
        y_mean = Y_test.mean(axis=1)
        y_std = Y_test.std(axis=1)
        y_norm = np.linalg.norm(Y_test, axis=1)

        feat_cols = {c: np.empty(n_test, dtype=float) for c in FEATURE_COLS}
        feat_cols["y_mean"] = y_mean
        feat_cols["y_std"] = y_std
        feat_cols["y_norm"] = y_norm
        feat_cols["noise_sigma"] = noise_test
        feat_cols["blur_sigma"] = bs_test

        for bs_key, idxs in test_groups.items():
            spec = cache[float(bs_key)]["spec_feat"]
            for k, v in spec.items():
                if k in feat_cols:
                    feat_cols[k][idxs] = float(v)

        X_feat = pd.DataFrame({c: feat_cols[c] for c in FEATURE_COLS})
        loga = model.predict(X_feat).astype(float)
        loga = np.clip(loga, log_alpha_min, log_alpha_max)
        alpha_pred = np.exp(loga).astype(float)

    mse_fixed_arr = np.empty(n_test, dtype=float)
    mse_pred_arr = np.empty(n_test, dtype=float)
    mse_oracle_arr = np.empty(n_test, dtype=float)

    psnr_fixed_arr = np.empty(n_test, dtype=float)
    psnr_pred_arr = np.empty(n_test, dtype=float)
    psnr_oracle_arr = np.empty(n_test, dtype=float)

    alpha_oracle_arr = np.empty(n_test, dtype=float)
    blur_out = np.empty(n_test, dtype=float)

    for bs_key, idxs in test_groups.items():
        entry = cache[float(bs_key)]
        blur_out[idxs] = float(entry["blur_sigma"])

        U, s, Vt = entry["svd_cache"]
        Yg = Y_test[idxs].T
        Xg = X_test[idxs].T
        Uy = U.T @ Yg

        s2 = s * s

        filt_fixed = s / (s2 + global_alpha)
        X_fixed = Vt.T @ (filt_fixed[:, None] * Uy)

        a_pred_g = alpha_pred[idxs]
        filt_pred = s[:, None] / (s2[:, None] + a_pred_g[None, :])
        X_pred = Vt.T @ (filt_pred * Uy)

        a_oracle_g, mse_oracle = _oracle_alpha_and_mse_batch(s, Vt, Xg, Uy, alphas)
        alpha_oracle_arr[idxs] = a_oracle_g

        diff_fixed = X_fixed - Xg
        diff_pred = X_pred - Xg

        mse_fixed = np.mean(diff_fixed * diff_fixed, axis=0)
        mse_pred = np.mean(diff_pred * diff_pred, axis=0)

        mse_fixed_arr[idxs] = mse_fixed
        mse_pred_arr[idxs] = mse_pred
        mse_oracle_arr[idxs] = mse_oracle

        psnr_fixed_arr[idxs] = np.where(mse_fixed > 0, 10.0 * np.log10(1.0 / mse_fixed), np.inf)
        psnr_pred_arr[idxs] = np.where(mse_pred > 0, 10.0 * np.log10(1.0 / mse_pred), np.inf)
        psnr_oracle_arr[idxs] = np.where(mse_oracle > 0, 10.0 * np.log10(1.0 / mse_oracle), np.inf)

    df = pd.DataFrame(
        {
            "blur_sigma": blur_out,
            "noise_sigma": noise_test,
            "alpha_fixed": float(global_alpha),
            "alpha_pred": alpha_pred.astype(float),
            "alpha_oracle": alpha_oracle_arr,
            "mse_fixed": mse_fixed_arr,
            "mse_pred": mse_pred_arr,
            "mse_oracle": mse_oracle_arr,
            "psnr_fixed": psnr_fixed_arr,
            "psnr_pred": psnr_pred_arr,
            "psnr_oracle": psnr_oracle_arr,
        }
    )

    out_dir = os.path.dirname(out_csv) or "."
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(out_csv, index=False)

    summary = {
        "model": str(model_name),
        "global_alpha": float(global_alpha),
        "mean_mse_fixed": float(df["mse_fixed"].mean()),
        "mean_mse_pred": float(df["mse_pred"].mean()),
        "mean_mse_oracle": float(df["mse_oracle"].mean()),
        "mean_psnr_fixed": float(df["psnr_fixed"].mean()),
        "mean_psnr_pred": float(df["psnr_pred"].mean()),
        "mean_psnr_oracle": float(df["psnr_oracle"].mean()),
    }

    return summary, df, cache
