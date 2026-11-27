"""PCA of the GD trajectory (NumPy SVD) and loss grid on that plane."""
import numpy as np
from . import nn


def pca_directions(snaps):
    final = snaps[-1]
    D = snaps - final
    U, S, Vt = np.linalg.svd(D, full_matrices=False)
    evr = S ** 2 / np.sum(S ** 2)
    dirs = Vt[:2]
    coords = D @ dirs.T
    return final, dirs, coords, evr


def loss_grid(final, dirs, coords, X, y, n_in, n_hidden, l2, res=61, margin=0.25):
    a_min, a_max = coords[:, 0].min(), coords[:, 0].max()
    b_min, b_max = coords[:, 1].min(), coords[:, 1].max()
    pa, pb = margin * (a_max - a_min), margin * (b_max - b_min)
    A = np.linspace(a_min - pa, a_max + pa, res)
    B = np.linspace(b_min - pb, b_max + pb, res)
    Z = np.zeros((res, res))
    for i, b in enumerate(B):
        for j, a in enumerate(A):
            theta = final + a * dirs[0] + b * dirs[1]
            Z[i, j] = nn.loss(nn.unflatten(theta, n_in, n_hidden), X, y, l2)
    return A, B, Z


def path_loss(final, dirs, coords, X, y, n_in, n_hidden, l2):
    return np.array([nn.loss(nn.unflatten(final + c[0] * dirs[0] + c[1] * dirs[1], n_in, n_hidden), X, y, l2)
                     for c in coords])
