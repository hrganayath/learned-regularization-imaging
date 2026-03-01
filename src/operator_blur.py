import numpy as np


def gaussian_kernel_2d(size=5, sigma=1.0):
    """Return a (size x size) normalized Gaussian kernel."""
    if size % 2 == 0:
        raise ValueError("size must be odd")
    ax = np.arange(-(size // 2), size // 2 + 1)
    xx, yy = np.meshgrid(ax, ax)
    K = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    K /= K.sum()
    return K


def build_blur_matrix(h=8, w=8, ksize=5, sigma=1.0, boundary="reflect"):
    """
    Build A in R^{(h*w) x (h*w)} such that vec(blurred_image) = A vec(image).
    boundary: 'reflect' or 'zero' (zero padding).
    """
    if boundary not in ("reflect", "zero"):
        raise ValueError("boundary must be 'reflect' or 'zero'")

    K = gaussian_kernel_2d(ksize, sigma)
    pad = ksize // 2
    n = h * w
    A = np.zeros((n, n), dtype=float)

    def idx(r, c):
        return r * w + c

    for r in range(h):
        for c in range(w):
            row = idx(r, c)

            # For each basis pixel e_{p,q}, compute its contribution to blurred pixel (r,c)
            for dr in range(-pad, pad + 1):
                for dc in range(-pad, pad + 1):
                    rr = r + dr
                    cc = c + dc
                    weight = K[dr + pad, dc + pad]

                    if boundary == "reflect":
                        # reflect indices into valid range
                        rr_ref = rr
                        cc_ref = cc
                        if rr_ref < 0:
                            rr_ref = -rr_ref - 1
                        if rr_ref >= h:
                            rr_ref = 2 * h - rr_ref - 1
                        if cc_ref < 0:
                            cc_ref = -cc_ref - 1
                        if cc_ref >= w:
                            cc_ref = 2 * w - cc_ref - 1

                        col = idx(rr_ref, cc_ref)
                        A[row, col] += weight

                    else:  # zero padding
                        if 0 <= rr < h and 0 <= cc < w:
                            col = idx(rr, cc)
                            A[row, col] += weight
                        # else outside -> contributes 0

    return A


def apply_A_to_image(A, img_2d):
    """img_2d shape (h,w) -> returns blurred image (h,w)."""
    h, w = img_2d.shape
    x = img_2d.reshape(-1)
    y = A.dot(x)
    return y.reshape(h, w)
