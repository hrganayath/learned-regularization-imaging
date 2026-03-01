import numpy as np
import matplotlib.pyplot as plt


def save_panel(imgs, titles, outpath, h=8, w=8):
    """
    imgs: list of vectors length h*w
    titles: list of strings
    """
    k = len(imgs)
    plt.figure(figsize=(3.2 * k, 3.2))
    for i, (x, t) in enumerate(zip(imgs, titles), 1):
        plt.subplot(1, k, i)
        plt.imshow(np.asarray(x).reshape(h, w), cmap="gray", vmin=0.0, vmax=1.0)
        plt.title(t)
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()
