"""Multinomial logistic regression (softmax) over sparse binary features.

Inference (both engines) runs on the weights stored in ``models/classifier.json``
(rounded to 6 decimals); the arithmetic is written as explicit loops in a fixed order
so that results are exactly reproducible run to run.

Training (Python only, used by ``scripts/train_classifier.py`` / ``scripts/evaluate.py``):
full-batch L-BFGS (scipy) on  sum_i -log p(y_i | x_i) + ||W||^2 / (2C)  (bias not
regularised), C chosen by stratified 5-fold cross-validation on the training set.
"""
from __future__ import annotations

import math

LABELS = ["definition", "explanation", "comparison", "application"]


def softmax(z):
    m = z[0]
    for v in z[1:]:
        if v > m:
            m = v
    e = [math.exp(v - m) for v in z]
    s = 0.0
    for v in e:
        s += v
    return [v / s for v in e]


class SoftmaxModel:
    """In-memory softmax model; supports online learning on top of loaded weights."""

    def __init__(self, labels, vocab, weights, bias, online_lr=0.5):
        self.labels = list(labels)
        self._init_vocab = dict(vocab)
        self._init_w = [list(map(float, row)) for row in weights]
        self._init_b = [float(x) for x in bias]
        self.online_lr = float(online_lr)
        self.reset()

    @classmethod
    def from_json(cls, obj):
        return cls(obj["labels"], obj["vocab"], obj["weights"], obj["bias"], obj.get("online_lr", 0.5))

    def reset(self):
        self.vocab = dict(self._init_vocab)
        self.W = [list(row) for row in self._init_w]
        self.b = list(self._init_b)
        self.learned = 0

    def logits(self, feats):
        L = len(self.labels)
        z = list(self.b)
        for name, v in feats.items():
            j = self.vocab.get(name)
            if j is None:
                continue
            for c in range(L):
                z[c] += self.W[c][j] * v
        return z

    def predict_proba(self, feats):
        return softmax(self.logits(feats))

    def contributions(self, feats, label_index, k=8):
        """Top signed contributions (weight x value) toward one label."""
        out = []
        for name, v in feats.items():
            j = self.vocab.get(name)
            if j is None:
                continue
            w = self.W[label_index][j]
            c = w * v
            if c != 0.0:
                out.append((name, w, c))
        out.sort(key=lambda x: (-abs(x[2]), x[0]))
        return [{"feature": n, "label": self.labels[label_index], "weight": w, "contribution": c}
                for (n, w, c) in out[:k]]

    def sgd_step(self, feats, target_index, lr=None):
        """One gradient step of the log-loss for a single example (no regulariser).
        Features never seen before get new zero-initialised weights."""
        if lr is None:
            lr = self.online_lr
        L = len(self.labels)
        for name in feats:
            if name not in self.vocab:
                self.vocab[name] = len(self.W[0])
                for c in range(L):
                    self.W[c].append(0.0)
        p = self.predict_proba(feats)
        for c in range(L):
            g = p[c] - (1.0 if c == target_index else 0.0)
            if g == 0.0:
                continue
            for name, v in feats.items():
                j = self.vocab[name]
                self.W[c][j] -= lr * g * v
            self.b[c] -= lr * g
        self.learned += 1


# ---------------------------------------------------------------------------
# training utilities (numpy / scipy; Python only)
# ---------------------------------------------------------------------------
def build_vocab(feature_dicts, min_df=2):
    df = {}
    for fd in feature_dicts:
        for name in fd:
            df[name] = df.get(name, 0) + 1
    names = sorted(n for n, c in df.items() if c >= min_df)
    return {n: i for i, n in enumerate(names)}


def to_matrix(feature_dicts, vocab):
    import numpy as np
    from scipy.sparse import csr_matrix
    rows, cols, vals = [], [], []
    for i, fd in enumerate(feature_dicts):
        for name, v in fd.items():
            j = vocab.get(name)
            if j is not None:
                rows.append(i)
                cols.append(j)
                vals.append(v)
    return csr_matrix((np.array(vals, dtype=np.float64), (np.array(rows, dtype=np.int64), np.array(cols, dtype=np.int64))),
                      shape=(len(feature_dicts), len(vocab)))


def fit_softmax(X, y, n_classes, C, max_iter=3000):
    """Full-batch L-BFGS for L2-regularised multinomial logistic regression.
    Returns (W [n_features x n_classes], b [n_classes], info)."""
    import numpy as np
    from scipy.optimize import minimize
    n, d = X.shape
    Y = np.zeros((n, n_classes))
    Y[np.arange(n), y] = 1.0
    lam = 1.0 / C
    XT = X.T.tocsr()

    def fg(theta):
        W = theta[: d * n_classes].reshape(d, n_classes)
        b = theta[d * n_classes:]
        Z = X @ W + b
        Z = Z - Z.max(axis=1, keepdims=True)
        lse = np.log(np.exp(Z).sum(axis=1, keepdims=True))
        logp = Z - lse
        loss = -(logp * Y).sum() + 0.5 * lam * (W * W).sum()
        P = np.exp(logp)
        G = P - Y
        gW = XT @ G + lam * W
        gb = G.sum(axis=0)
        return loss, np.concatenate([gW.ravel(), gb])

    theta0 = np.zeros(d * n_classes + n_classes)
    res = minimize(fg, theta0, jac=True, method="L-BFGS-B",
                   options={"maxiter": max_iter, "maxcor": 20, "ftol": 1e-12, "gtol": 1e-7})
    W = res.x[: d * n_classes].reshape(d, n_classes)
    b = res.x[d * n_classes:]
    return W, b, {"iterations": int(res.nit), "converged": bool(res.success), "loss": float(res.fun)}


def stratified_folds(y, k=5, seed=13):
    """Deterministic stratified k-fold assignment: returns fold id per example."""
    import numpy as np
    rng = np.random.RandomState(seed)
    y = np.asarray(y)
    fold = np.zeros(len(y), dtype=int)
    for c in sorted(set(y.tolist())):
        idx = np.where(y == c)[0]
        idx = idx[rng.permutation(len(idx))]
        for r, i in enumerate(idx):
            fold[i] = r % k
    return fold


def predict_matrix(X, W, b):
    import numpy as np
    Z = X @ W + b
    Z = Z - Z.max(axis=1, keepdims=True)
    P = np.exp(Z)
    return P / P.sum(axis=1, keepdims=True)


def metrics(gold, pred, labels=LABELS):
    """accuracy, macro-F1, per-class P/R/F1/support, confusion (rows gold, cols pred)."""
    idx = {l: i for i, l in enumerate(labels)}
    L = len(labels)
    conf = [[0] * L for _ in range(L)]
    for g, p in zip(gold, pred):
        conf[idx[g]][idx[p]] += 1
    n = len(gold)
    correct = sum(conf[i][i] for i in range(L))
    per = {}
    f1s = []
    for i, lab in enumerate(labels):
        tp = conf[i][i]
        fp = sum(conf[r][i] for r in range(L)) - tp
        fn = sum(conf[i]) - tp
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        per[lab] = {"precision": p, "recall": r, "f1": f, "support": sum(conf[i])}
        f1s.append(f)
    return {
        "accuracy": correct / n if n else 0.0,
        "macro_f1": sum(f1s) / L,
        "per_class": per,
        "confusion": conf,
        "n": n,
    }


def choose_margin_threshold(margins, correct, target=0.70, min_count=10, step=0.01):
    """Largest margin t such that the accuracy of predictions with margin < t is
    below `target` (computed on out-of-fold train predictions).  Returns
    (threshold, curve)."""
    pairs = sorted(zip(margins, correct))
    curve = []
    best = 0.0
    t = step
    while t <= 1.0 + 1e-9:
        sel = [c for (m, c) in pairs if m < t]
        if len(sel) >= min_count:
            acc = sum(sel) / len(sel)
            curve.append([round(t, 2), round(acc, 6), len(sel)])
            if acc < target:
                best = round(t, 2)
        t += step
    return best, curve
