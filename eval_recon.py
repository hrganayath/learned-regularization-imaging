import os
import numpy as np
from sklearn.datasets import load_digits

from src.learn_alpha import train_eval
from src.plot_recon_panels import save_panel
from src.reconstruct_eval import build_feature_row, evaluate_recon
from src.tikhonov import alpha_grid, oracle_alpha_by_grid, tikhonov_svd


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


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(base_dir, "results")
    figs_dir = os.path.join(results_dir, "figures")
    os.makedirs(figs_dir, exist_ok=True)

    dataset_csv = os.path.join(results_dir, "alpha_dataset.csv")
    recon_csv = os.path.join(results_dir, "recon_metrics.csv")

    _, _, _, models, _ = train_eval(csv_path=dataset_csv, seed=42, test_size=0.2)
    model = models["rf"]

    summary, df, cache = evaluate_recon(
        seed=42,
        n_samples=900,
        model=model,
        model_name="rf",
        out_csv=recon_csv,
    )

    print("Reconstruction summary:")
    for k, v in summary.items():
        print(k, ":", v)

    rng = np.random.default_rng(0)
    idxs = rng.choice(len(df), size=3, replace=False)

    digits = load_digits()
    images = digits.images.astype(float)
    images /= float(images.max())

    alphas = np.asarray(alpha_grid(), dtype=float)
    log_alpha_min = float(np.log(alphas.min()))
    log_alpha_max = float(np.log(alphas.max()))

    for j, ridx in enumerate(idxs):
        img = images[int(rng.integers(0, images.shape[0]))]
        x_true = img.reshape(-1)

        bs = float(df.iloc[ridx]["blur_sigma"])
        ns = float(df.iloc[ridx]["noise_sigma"])

        entry, bs_key = _cache_get(cache, bs)
        A = entry["A"]
        svd_cache = entry["svd_cache"]
        spec_feat = entry["spec_feat"]

        y_clean = A.dot(x_true)
        y_obs = y_clean + ns * rng.standard_normal(size=y_clean.shape)

        a_oracle, _ = oracle_alpha_by_grid(A, y_obs, x_true, alphas=alphas, svd_cache=svd_cache)

        xrow = build_feature_row(y_obs, ns, bs_key, spec_feat)
        loga_pred = float(model.predict(xrow)[0])
        loga_pred = float(np.clip(loga_pred, log_alpha_min, log_alpha_max))
        a_pred = float(np.exp(loga_pred))

        a_fixed = float(summary["global_alpha"])

        x_hat_fixed = tikhonov_svd(A, y_obs, a_fixed, svd_cache=svd_cache)
        x_hat_pred = tikhonov_svd(A, y_obs, a_pred, svd_cache=svd_cache)
        x_hat_oracle = tikhonov_svd(A, y_obs, a_oracle, svd_cache=svd_cache)

        outpath = os.path.join(figs_dir, f"recon_panel_{j + 1}.png")
        save_panel(
            imgs=[x_true, y_obs, x_hat_fixed, x_hat_pred, x_hat_oracle],
            titles=[
                "true x",
                f"observed y\n(blur={float(entry['blur_sigma'])}, noise={ns})",
                "fixed alpha",
                "ML alpha",
                "oracle alpha",
            ],
            outpath=outpath,
        )
        print("Saved:", outpath)


if __name__ == "__main__":
    main()
