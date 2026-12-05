"""Greedy averaged-perceptron POS tagger.

* Tag set: joint ``UPOS|XPOS`` classes (e.g. ``AUX|VBZ``, ``PROPN|NNP``) - one model
  predicts both levels consistently (see docs/core_nlp.md for the comparison that
  motivated this choice).
* Decoding: left to right; the two previously *predicted* tags are features.
* Tag dictionary: frequent, unambiguous words (seen >= 20 times with one tag >= 97% of
  the time) are tagged by lookup.
* Scoring: score(c) = sum of w[f][c] over active features f, accumulated in feature
  order then class-list order (deterministic floating-point sums);
  ties go to the lowest class index.

The weights are trained by ``scripts/train_tagger.py`` and loaded from the exported,
rounded ``models/tagger.json`` (never from in-memory training weights).
"""

from __future__ import annotations

import json

START = "<s>"
START2 = "<s2>"
END = "</s>"
END2 = "</s2>"


def word_shape(word: str) -> str:
    """Collapsed orthographic shape: Define -> Xx, TCP -> X, 3.14 -> d.d, e.g. -> x.x."""
    out = []
    prev = ""
    for ch in word:
        if "A" <= ch <= "Z":
            c = "X"
        elif "a" <= ch <= "z":
            c = "x"
        elif "0" <= ch <= "9":
            c = "d"
        elif ch.isalpha():
            c = "a"
        else:
            c = ch
        if c != prev:
            out.append(c)
            prev = c
    return "".join(out)


def _suffix(s: str, k: int) -> str:
    return s[len(s) - k:] if len(s) >= k else s


def sentence_context(words):
    """Per-sentence precomputation shared by all positions."""
    lows = [w.lower() for w in words]
    shapes = [word_shape(w) for w in words]
    return lows, shapes


def tag_features(i, words, lows, shapes, p1, p2):
    """Feature strings for position ``i`` given the two previous predicted tags."""
    w = words[i]
    l = lows[i]
    n = len(words)
    sh = shapes[i]
    lm1 = lows[i - 1] if i > 0 else START
    lm2 = lows[i - 2] if i > 1 else START2
    lp1 = lows[i + 1] if i + 1 < n else END
    lp2 = lows[i + 2] if i + 2 < n else END2
    f = [
        "b",
        "w=" + w,
        "l=" + l,
        "sh=" + sh,
        "t1=" + p1,
        "t2=" + p2,
        "t12=" + p2 + " " + p1,
        "t1l=" + p1 + " " + l,
        "l-1=" + lm1,
        "l-2=" + lm2,
        "l+1=" + lp1,
        "l+2=" + lp2,
        "l-1l=" + lm1 + " " + l,
        "ll+1=" + l + " " + lp1,
        "s3-1=" + _suffix(lm1, 3),
        "s3+1=" + _suffix(lp1, 3),
        "t1l+1=" + p1 + " " + lp1,
    ]
    m = len(l)
    for k in (1, 2, 3, 4):
        if m >= k:
            f.append("s" + str(k) + "=" + l[m - k:])
    for k in (1, 2, 3, 4):
        if m >= k:
            f.append("p" + str(k) + "=" + l[:k])
    if i == 0:
        f.append("first=" + sh)
    has_digit = has_hyph = has_upper = False
    for ch in w:
        if "0" <= ch <= "9":
            has_digit = True
        elif ch == "-":
            has_hyph = True
        elif "A" <= ch <= "Z":
            has_upper = True
    if has_digit:
        f.append("dig")
    if has_hyph:
        f.append("hyph")
    if has_upper:
        f.append("up" if i > 0 else "up0")
    return f


class Tagger:
    def __init__(self, model: dict):
        self.meta = model.get("meta", {})
        self.classes = model["classes"]
        self.upos = [c.split("|")[0] for c in self.classes]
        self.xpos = [c.split("|")[1] for c in self.classes]
        self.tagdict = model["tagdict"]              # word -> class index
        self.weights = {}
        for feat, flat in model["weights"].items():
            self.weights[feat] = (tuple(flat[0::2]), tuple(flat[1::2]))

    @classmethod
    def load(cls, path: str) -> "Tagger":
        with open(path, encoding="utf-8") as fh:
            return cls(json.load(fh))

    def predict_index(self, feats) -> int:
        nc = len(self.classes)
        scores = [0.0] * nc
        W = self.weights
        for f in feats:
            e = W.get(f)
            if e is not None:
                cs, ws = e
                for j in range(len(cs)):
                    scores[cs[j]] += ws[j]
        best = 0
        bs = scores[0]
        for c in range(1, nc):
            if scores[c] > bs:
                bs = scores[c]
                best = c
        return best

    def tag_indices(self, words):
        lows, shapes = sentence_context(words)
        p1, p2 = START, START2
        out = []
        for i, w in enumerate(words):
            c = self.tagdict.get(w)
            if c is None:
                c = self.predict_index(tag_features(i, words, lows, shapes, p1, p2))
            out.append(c)
            p2 = p1
            p1 = self.classes[c]
        return out

    def tag(self, words):
        """-> [(upos, xpos)] for a list of word strings."""
        return [(self.upos[c], self.xpos[c]) for c in self.tag_indices(words)]


__all__ = ["Tagger", "tag_features", "sentence_context", "word_shape"]
