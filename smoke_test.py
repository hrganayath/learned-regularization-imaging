import numpy as np
from sklearn.datasets import load_digits

from src.operator_blur import build_blur_matrix, apply_A_to_image
from src.tikhonov import oracle_alpha_by_grid, tikhonov_svd, alpha_grid

def main():
    digits = load_digits()
    img = digits.images[0].astype(float)  # 8x8
    img /= img.max()  # normalize to [0,1]
    x_true = img.reshape(-1)

    A = build_blur_matrix(h=8, w=8, ksize=5, sigma=1.0, boundary="reflect")

    # Create observation y = A x + noise
    y_clean = A.dot(x_true)
    sigma_noise = 0.05
    rng = np.random.default_rng(0)
    y = y_clean + sigma_noise * rng.standard_normal(size=y_clean.shape)

    # Find oracle alpha* by grid search
    alphas = alpha_grid()
    alpha_star, mse_curve = oracle_alpha_by_grid(A, y, x_true, alphas=alphas)

    # Reconstruct with alpha*
    x_hat = tikhonov_svd(A, y, alpha_star)

    print("alpha_star =", alpha_star)
    print("mse(alpha_star) =", float(np.mean((x_hat - x_true) ** 2)))
    print("mse(noisy obs vs true) =", float(np.mean((y - x_true) ** 2)))  # not same space but gives a rough sense

if __name__ == "__main__":
    main()
