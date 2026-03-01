import numpy as np


def estimate_noise_sigma(y, y_clean=None):
    """
    For v1 we can use true sigma if we generated it.
    If y_clean is provided, estimate sigma = std(y - y_clean).
    """
    if y_clean is None:
        return None
    r = y - y_clean
    return float(np.std(r))


def spectral_features_from_singular_values(s):
    """
    s: singular values of A (descending)
    Returns a small, stable feature dict.
    """
    s = np.asarray(s, dtype=float)
    smax = float(s[0])
    smin = float(s[-1]) if float(s[-1]) > 0 else np.finfo(float).tiny
    kappa = smax / smin

    # simple "shape" descriptor: slope of log(s) vs index (least squares fit)
    idx = np.arange(1, len(s) + 1, dtype=float)
    log_s = np.log(s + 1e-300)
    Afit = np.vstack([idx, np.ones_like(idx)]).T
    slope, intercept = np.linalg.lstsq(Afit, log_s, rcond=None)[0]

    return {
        "log_smax": float(np.log(smax + 1e-300)),
        "log_smin": float(np.log(smin + 1e-300)),
        "log_kappa": float(np.log(kappa + 1e-300)),
        "sv_slope": float(slope),
    }


def observation_features(y):
    y = np.asarray(y, dtype=float)
    return {
        "y_mean": float(np.mean(y)),
        "y_std": float(np.std(y)),
        "y_norm": float(np.linalg.norm(y)),
    }
