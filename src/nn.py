"""2 katmanli MLP, saf NumPy: X -> tanh(XW1+b1) -> sigmoid(hW2+b2). BCE + L2."""
import numpy as np


def init_params(n_in, n_hidden, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "W1": rng.normal(0, np.sqrt(1.0 / n_in), (n_in, n_hidden)),
        "b1": np.zeros(n_hidden),
        "W2": rng.normal(0, np.sqrt(1.0 / n_hidden), (n_hidden, 1)),
        "b2": np.zeros(1),
    }


KEYS = ["W1", "b1", "W2", "b2"]


def flatten(params):
    return np.concatenate([params[k].ravel() for k in KEYS])


def unflatten(theta, n_in, n_hidden):
    shapes = {"W1": (n_in, n_hidden), "b1": (n_hidden,), "W2": (n_hidden, 1), "b2": (1,)}
    out, i = {}, 0
    for k in KEYS:
        s = int(np.prod(shapes[k]))
        out[k] = theta[i:i + s].reshape(shapes[k]); i += s
    return out


def sigmoid(z):
    return 0.5 * (1 + np.tanh(0.5 * z))  # numerically stable


def forward(params, X):
    Z1 = X @ params["W1"] + params["b1"]
    H = np.tanh(Z1)
    Z2 = H @ params["W2"] + params["b2"]
    P = sigmoid(Z2).ravel()
    return P, {"X": X, "H": H, "Z2": Z2.ravel()}


def bce(p, y, eps=1e-12):
    p = np.clip(p, eps, 1 - eps)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def loss(params, X, y, l2=0.0):
    p, _ = forward(params, X)
    return bce(p, y) + 0.5 * l2 * (np.sum(params["W1"] ** 2) + np.sum(params["W2"] ** 2))


def backward(params, cache, y, l2=0.0):
    X, H = cache["X"], cache["H"]
    n = X.shape[0]
    P = sigmoid(cache["Z2"])
    dZ2 = ((P - y) / n)[:, None]                 # dL/dZ2 for sigmoid + BCE
    dW2 = H.T @ dZ2 + l2 * params["W2"]
    db2 = dZ2.sum(axis=0)
    dH = dZ2 @ params["W2"].T
    dZ1 = dH * (1 - H ** 2)                      # tanh'
    dW1 = X.T @ dZ1 + l2 * params["W1"]
    db1 = dZ1.sum(axis=0)
    return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}


def train_gd(params, Xtr, ytr, Xva, yva, lr=0.5, epochs=2000, l2=1e-3, record=True):
    """Full-batch GD. Records the flattened parameter vector at every step."""
    snaps = [flatten(params).copy()]
    tr_hist, va_hist = [loss(params, Xtr, ytr, l2)], [loss(params, Xva, yva, l2)]
    for _ in range(epochs):
        _, cache = forward(params, Xtr)
        g = backward(params, cache, ytr, l2)
        for k in KEYS:
            params[k] = params[k] - lr * g[k]
        if record:
            snaps.append(flatten(params).copy())
            tr_hist.append(loss(params, Xtr, ytr, l2))
            va_hist.append(loss(params, Xva, yva, l2))
    return params, np.array(snaps), np.array(tr_hist), np.array(va_hist)
