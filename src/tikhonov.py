import numpy as np


def tikhonov_svd(A, y, alpha, svd_cache=None):
    """
    Solve min_x ||Ax - y||^2 + alpha ||x||^2 using SVD spectral formula.
    Returns x_hat.
    """
    if svd_cache is None:
        U, s, Vt = np.linalg.svd(A, full_matrices=False)
    else:
        U, s, Vt = svd_cache

    # x = V diag(s/(s^2+alpha)) U^T y
    Uy = U.T.dot(y)
    filt = s / (s**2 + float(alpha))
    x = Vt.T.dot(filt * Uy)
    return x


def alpha_grid():
    """A reasonable default alpha grid (log-spaced)."""
    return np.logspace(-8, 2, 40)


def oracle_alpha_by_grid(A, y, x_true, alphas=None, svd_cache=None):
    """
    For a single sample: find alpha* minimizing MSE(x_hat(alpha), x_true).
    Returns (alpha_star, mse_curve), where mse_curve aligns with alphas.
    """
    if alphas is None:
        alphas = alpha_grid()
    alphas = np.asarray(alphas, dtype=float)

    if svd_cache is None:
        U, s, Vt = np.linalg.svd(A, full_matrices=False)
        svd_cache = (U, s, Vt)

    mse = np.zeros_like(alphas)
    for i, a in enumerate(alphas):
        x_hat = tikhonov_svd(A, y, a, svd_cache=svd_cache)
        diff = x_hat - x_true
        mse[i] = float(np.mean(diff * diff))

    j = int(np.argmin(mse))
    return float(alphas[j]), mse
