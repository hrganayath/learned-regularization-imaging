import numpy as np
import matplotlib.pyplot as plt


def plot_pred_vs_true(y_true, y_pred, outpath, title):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    plt.figure()
    plt.scatter(y_true, y_pred, s=12, alpha=0.6)
    lo = float(min(y_true.min(), y_pred.min()))
    hi = float(max(y_true.max(), y_pred.max()))
    plt.plot([lo, hi], [lo, hi])
    plt.xlabel("True log(alpha*)")
    plt.ylabel("Predicted log(alpha*)")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()
