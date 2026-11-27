"""Merkezi sonlu farkla gradyan kontrolu / central-difference gradient check."""
import numpy as np
from . import nn


def gradcheck(X, y, n_hidden=8, l2=1e-3, h=1e-5, seed=1):
    n_in = X.shape[1]
    params = nn.init_params(n_in, n_hidden, seed)
    _, cache = nn.forward(params, X)
    g_an = nn.flatten(nn.backward(params, cache, y, l2))
    theta = nn.flatten(params)
    g_num = np.zeros_like(theta)
    f = lambda t: nn.loss(nn.unflatten(t, n_in, n_hidden), X, y, l2)
    for i in range(theta.size):
        tp, tm = theta.copy(), theta.copy()
        tp[i] += h; tm[i] -= h
        g_num[i] = (f(tp) - f(tm)) / (2 * h)
    rel = np.linalg.norm(g_an - g_num) / (np.linalg.norm(g_an) + np.linalg.norm(g_num))
    max_abs = np.max(np.abs(g_an - g_num))
    return rel, max_abs, theta.size
