"""Multi-class averaged perceptron used for *training* the tagger and the parser.

Weights live in a dense numpy matrix W[feature_row, class].  The feature vocabulary
(string -> row) is fixed before training (features seen in gold configurations with
count >= min_count), so memory is bounded; unseen features are simply ignored.

Averaging uses the Daume III trick: alongside W keep U, and at "time" c (number of
examples seen so far) an update  W[f,y] += d  is mirrored by  U[f,y] += c*d.  The
average of all intermediate weight vectors is then  W_avg = W - U / c, computed once at
the end instead of summing W after every example.

Inference in the shipped engines does NOT use this class: the averaged weights are
pruned, rounded to 6 decimals, exported to JSON and re-loaded (contract rule).
"""

from __future__ import annotations

import numpy as np


class AveragedPerceptron:
    def __init__(self, vocab: dict, n_classes: int):
        self.vocab = vocab
        self.n_classes = n_classes
        n = max(1, len(vocab))
        self.W = np.zeros((n, n_classes), dtype=np.float32)
        self.U = np.zeros((n, n_classes), dtype=np.float64)
        self.c = 1
        self.updates = 0

    def rows(self, feats):
        get = self.vocab.get
        r = []
        for f in feats:
            j = get(f)
            if j is not None:
                r.append(j)
        return r

    def scores(self, rows):
        if not rows:
            return np.zeros(self.n_classes, dtype=np.float32)
        return self.W[rows].sum(axis=0)

    def update(self, rows, gold, pred, amount=1.0):
        if gold == pred or not rows:
            return
        self.W[rows, gold] += amount
        self.W[rows, pred] -= amount
        self.U[rows, gold] += self.c * amount
        self.U[rows, pred] -= self.c * amount
        self.updates += 1

    def tick(self):
        self.c += 1

    def averaged(self, chunk=65536):
        """W - U/c as float32, computed in row chunks to bound peak memory."""
        out = np.empty(self.W.shape, dtype=np.float32)
        for a in range(0, self.W.shape[0], chunk):
            b = a + chunk
            out[a:b] = self.W[a:b] - (self.U[a:b] / self.c)
        return out


def export_sparse(avg, inv_vocab, threshold):
    """Prune |w| < threshold and round to 6 decimals.

    Returns {feature: [class, weight, class, weight, ...]} (classes ascending) and the
    number of kept weights.  ``inv_vocab[row]`` is the feature string of a row.
    """
    out = {}
    kept = 0
    mask = np.abs(avg) >= threshold
    rows_nz = np.nonzero(mask.any(axis=1))[0]
    for r in rows_nz:
        cls = np.nonzero(mask[r])[0]
        flat = []
        for c in cls:
            v = round(float(avg[r, c]), 6)
            if v == 0.0:
                continue
            if v == int(v):
                v = int(v)
            flat.append(int(c))
            flat.append(v)
        if flat:
            out[inv_vocab[r]] = flat
            kept += len(flat) // 2
    return out, kept
