"""Labeled transition-based dependency parser (arc-hybrid, averaged perceptron).


Transition system (Kuhlmann, Gomez-Rodriguez & Satta 2011 "arc-hybrid") with the
artificial ROOT placed at the *end* of the buffer (Ballesteros & Nivre 2013):

    configuration  (stack S, buffer B = [b .. n-1, ROOT], arcs A)
    SHIFT          move b from the buffer onto the stack            (b is a word)
    LEFT-l         pop s0 and add arc  b --l--> s0                  (stack not empty)
    RIGHT-l        pop s0 and add arc  s1 --l--> s0                 (|S| >= 2)

    LEFT-root (b = ROOT) is only allowed when s0 is the last word on the stack, and the
    label must be "root"; ROOT never gets any other dependent.  Hence every finished
    parse is a single-rooted tree: each word gets exactly one head, root = -1.

A sentence of n words always takes exactly 2n transitions.

Scoring: every labeled transition is a class of a multi-class averaged perceptron;
score(t) = sum of w[f][t] over the features f of the configuration (Zhang & Nivre 2011
style templates: words / POS of s0 s1 s2 b0 b1 b2, left/right-most children and their
labels, distance, valency, label sets).  The highest-scoring *valid* transition is
applied (greedy); ties go to the lowest class index.
"""

from __future__ import annotations

import json

SHIFT, LEFT, RIGHT = 0, 1, 2
ROOT_LABEL = "root"
ROOT_TOKEN = "<R>"

# Feature templates, in extraction order.  A feature string is "<index>:<value>".
TEMPLATES = [
    # unigrams
    "S0w", "S0p", "S0wp", "S1w", "S1p", "S1wp", "S2w", "S2p",
    "B0w", "B0p", "B0wp", "B1w", "B1p", "B1wp", "B2w", "B2p",
    # pairs
    "S0wp+B0wp", "S0wp+B0w", "S0w+B0wp", "S0wp+B0p", "S0p+B0wp", "S0w+B0w", "S0p+B0p",
    "B0p+B1p", "S1p+S0p", "S1w+S0w", "S1wp+S0p", "S1p+S0wp", "S1w+B0w", "S1p+B0p",
    # triples
    "B0p+B1p+B2p", "S0p+B0p+B1p", "S1p+S0p+B0p", "S2p+S1p+S0p",
    "S0p+S0L1p+B0p", "S0p+S0R1p+B0p", "S0p+B0p+B0L1p", "S1p+S1R1p+S0p", "S1p+S0p+S0L1p",
    # distance
    "S0w+d", "S0p+d", "B0w+d", "B0p+d", "S0w+B0w+d", "S0p+B0p+d", "S1p+S0p+d10",
    # valency
    "S0w+vr", "S0p+vr", "S0w+vl", "S0p+vl", "B0w+vl", "B0p+vl", "S1p+vr1",
    # children (2nd order)
    "S0L1w", "S0L1p", "S0L1l", "S0R1w", "S0R1p", "S0R1l", "B0L1w", "B0L1p", "B0L1l",
    "S1L1l", "S1R1l", "S1R1p",
    # 3rd order
    "S0L2w", "S0L2p", "S0L2l", "S0R2w", "S0R2p", "S0R2l", "B0L2w", "B0L2p", "B0L2l",
    "S0p+S0L1p+S0L2p", "S0p+S0R1p+S0R2p", "B0p+B0L1p+B0L2p",
    # label sets
    "S0w+sr", "S0p+sr", "S0w+sl", "S0p+sl", "B0w+sl", "B0p+sl",
    # label of children + words
    "S0p+S0L1l+S0R1l", "B0p+B0L1l", "S1p+S1R1l+S0p",
]


def _dist(d: int) -> str:
    if d < 5:
        return str(d)
    if d < 10:
        return "5"
    return "10"


class State:
    """Parser configuration.  Tokens 0..n-1 are words, n is ROOT."""

    __slots__ = ("n", "stack", "b", "heads", "labels", "lefts", "rights")

    def __init__(self, n: int):
        self.n = n
        self.stack = []
        self.b = 0
        self.heads = [-2] * n          # -2 = not yet attached; n = ROOT
        self.labels = [""] * n
        self.lefts = [[] for _ in range(n + 1)]   # left children, leftmost first
        self.rights = [[] for _ in range(n + 1)]  # right children, rightmost last

    def terminal(self) -> bool:
        return self.b == self.n and not self.stack

    def valid_moves(self):
        """(can_shift, can_left, can_right, left_must_be_root)."""
        n, b, k = self.n, self.b, len(self.stack)
        can_shift = b < n
        can_left = k >= 1 and (b < n or k == 1)
        can_right = k >= 2
        return can_shift, can_left, can_right, b == n

    def apply(self, move: int, label: str):
        if move == SHIFT:
            self.stack.append(self.b)
            self.b += 1
        elif move == LEFT:
            s0 = self.stack.pop()
            h = self.b
            self.heads[s0] = h
            self.labels[s0] = label
            self.lefts[h].insert(0, s0)
        else:
            s0 = self.stack.pop()
            h = self.stack[-1]
            self.heads[s0] = h
            self.labels[s0] = label
            self.rights[h].append(s0)


def parser_features(st: State, W, P):
    """Feature strings of a configuration.

    ``W``/``P``: lower-cased words / XPOS tags with ROOT appended at index n.
    """
    stack = st.stack
    k = len(stack)
    s0 = stack[-1] if k > 0 else -1
    s1 = stack[-2] if k > 1 else -1
    s2 = stack[-3] if k > 2 else -1
    b0 = st.b
    n = st.n
    b1 = b0 + 1 if b0 + 1 <= n else -1
    b2 = b0 + 2 if b0 + 2 <= n else -1
    lefts, rights, labels = st.lefts, st.rights, st.labels

    s0w = W[s0] if s0 >= 0 else ""
    s0p = P[s0] if s0 >= 0 else ""
    s1w = W[s1] if s1 >= 0 else ""
    s1p = P[s1] if s1 >= 0 else ""
    s2w = W[s2] if s2 >= 0 else ""
    s2p = P[s2] if s2 >= 0 else ""
    b0w = W[b0]
    b0p = P[b0]
    b1w = W[b1] if b1 >= 0 else ""
    b1p = P[b1] if b1 >= 0 else ""
    b2w = W[b2] if b2 >= 0 else ""
    b2p = P[b2] if b2 >= 0 else ""

    s0L = lefts[s0] if s0 >= 0 else []
    s0R = rights[s0] if s0 >= 0 else []
    s1L = lefts[s1] if s1 >= 0 else []
    s1R = rights[s1] if s1 >= 0 else []
    b0L = lefts[b0]
    s0l1 = s0L[0] if s0L else -1
    s0l2 = s0L[1] if len(s0L) > 1 else -1
    s0r1 = s0R[-1] if s0R else -1
    s0r2 = s0R[-2] if len(s0R) > 1 else -1
    b0l1 = b0L[0] if b0L else -1
    b0l2 = b0L[1] if len(b0L) > 1 else -1
    s1l1 = s1L[0] if s1L else -1
    s1r1 = s1R[-1] if s1R else -1

    s0l1w = W[s0l1] if s0l1 >= 0 else ""
    s0l1p = P[s0l1] if s0l1 >= 0 else ""
    s0l1l = labels[s0l1] if s0l1 >= 0 else ""
    s0l2w = W[s0l2] if s0l2 >= 0 else ""
    s0l2p = P[s0l2] if s0l2 >= 0 else ""
    s0l2l = labels[s0l2] if s0l2 >= 0 else ""
    s0r1w = W[s0r1] if s0r1 >= 0 else ""
    s0r1p = P[s0r1] if s0r1 >= 0 else ""
    s0r1l = labels[s0r1] if s0r1 >= 0 else ""
    s0r2w = W[s0r2] if s0r2 >= 0 else ""
    s0r2p = P[s0r2] if s0r2 >= 0 else ""
    s0r2l = labels[s0r2] if s0r2 >= 0 else ""
    b0l1w = W[b0l1] if b0l1 >= 0 else ""
    b0l1p = P[b0l1] if b0l1 >= 0 else ""
    b0l1l = labels[b0l1] if b0l1 >= 0 else ""
    b0l2w = W[b0l2] if b0l2 >= 0 else ""
    b0l2p = P[b0l2] if b0l2 >= 0 else ""
    b0l2l = labels[b0l2] if b0l2 >= 0 else ""
    s1l1l = labels[s1l1] if s1l1 >= 0 else ""
    s1r1l = labels[s1r1] if s1r1 >= 0 else ""
    s1r1p = P[s1r1] if s1r1 >= 0 else ""

    d = _dist(b0 - s0) if s0 >= 0 else ""
    d10 = _dist(s0 - s1) if s1 >= 0 else ""
    s0vl = str(len(s0L))
    s0vr = str(len(s0R))
    b0vl = str(len(b0L))
    s1vr = str(len(s1R))
    s0sl = ",".join(sorted(set(labels[x] for x in s0L)))
    s0sr = ",".join(sorted(set(labels[x] for x in s0R)))
    b0sl = ",".join(sorted(set(labels[x] for x in b0L)))

    s0wp = s0w + "/" + s0p
    s1wp = s1w + "/" + s1p
    b0wp = b0w + "/" + b0p
    b1wp = b1w + "/" + b1p

    return [
        "0:" + s0w, "1:" + s0p, "2:" + s0wp, "3:" + s1w, "4:" + s1p, "5:" + s1wp,
        "6:" + s2w, "7:" + s2p,
        "8:" + b0w, "9:" + b0p, "10:" + b0wp, "11:" + b1w, "12:" + b1p, "13:" + b1wp,
        "14:" + b2w, "15:" + b2p,
        "16:" + s0wp + " " + b0wp, "17:" + s0wp + " " + b0w, "18:" + s0w + " " + b0wp,
        "19:" + s0wp + " " + b0p, "20:" + s0p + " " + b0wp, "21:" + s0w + " " + b0w,
        "22:" + s0p + " " + b0p, "23:" + b0p + " " + b1p, "24:" + s1p + " " + s0p,
        "25:" + s1w + " " + s0w, "26:" + s1wp + " " + s0p, "27:" + s1p + " " + s0wp,
        "28:" + s1w + " " + b0w, "29:" + s1p + " " + b0p,
        "30:" + b0p + " " + b1p + " " + b2p, "31:" + s0p + " " + b0p + " " + b1p,
        "32:" + s1p + " " + s0p + " " + b0p, "33:" + s2p + " " + s1p + " " + s0p,
        "34:" + s0p + " " + s0l1p + " " + b0p, "35:" + s0p + " " + s0r1p + " " + b0p,
        "36:" + s0p + " " + b0p + " " + b0l1p, "37:" + s1p + " " + s1r1p + " " + s0p,
        "38:" + s1p + " " + s0p + " " + s0l1p,
        "39:" + s0w + " " + d, "40:" + s0p + " " + d, "41:" + b0w + " " + d,
        "42:" + b0p + " " + d, "43:" + s0w + " " + b0w + " " + d,
        "44:" + s0p + " " + b0p + " " + d, "45:" + s1p + " " + s0p + " " + d10,
        "46:" + s0w + " " + s0vr, "47:" + s0p + " " + s0vr, "48:" + s0w + " " + s0vl,
        "49:" + s0p + " " + s0vl, "50:" + b0w + " " + b0vl, "51:" + b0p + " " + b0vl,
        "52:" + s1p + " " + s1vr,
        "53:" + s0l1w, "54:" + s0l1p, "55:" + s0l1l, "56:" + s0r1w, "57:" + s0r1p,
        "58:" + s0r1l, "59:" + b0l1w, "60:" + b0l1p, "61:" + b0l1l,
        "62:" + s1l1l, "63:" + s1r1l, "64:" + s1r1p,
        "65:" + s0l2w, "66:" + s0l2p, "67:" + s0l2l, "68:" + s0r2w, "69:" + s0r2p,
        "70:" + s0r2l, "71:" + b0l2w, "72:" + b0l2p, "73:" + b0l2l,
        "74:" + s0p + " " + s0l1p + " " + s0l2p, "75:" + s0p + " " + s0r1p + " " + s0r2p,
        "76:" + b0p + " " + b0l1p + " " + b0l2p,
        "77:" + s0w + " " + s0sr, "78:" + s0p + " " + s0sr, "79:" + s0w + " " + s0sl,
        "80:" + s0p + " " + s0sl, "81:" + b0w + " " + b0sl, "82:" + b0p + " " + b0sl,
        "83:" + s0p + " " + s0l1l + " " + s0r1l, "84:" + b0p + " " + b0l1l,
        "85:" + s1p + " " + s1r1l + " " + s0p,
    ]


def make_classes(left_labels, right_labels):
    """Class list: SHIFT, LEFT-<l> (sorted, incl. root), RIGHT-<l> (sorted)."""
    classes = ["SHIFT"]
    classes += ["L-" + l for l in sorted(left_labels)]
    classes += ["R-" + l for l in sorted(right_labels)]
    return classes


def parse_class(name: str):
    if name == "SHIFT":
        return SHIFT, ""
    if name.startswith("L-"):
        return LEFT, name[2:]
    return RIGHT, name[2:]


class DepParser:
    def __init__(self, model: dict):
        self.meta = model.get("meta", {})
        self.classes = model["classes"]
        self.moves = []
        self.move_labels = []
        for c in self.classes:
            m, l = parse_class(c)
            self.moves.append(m)
            self.move_labels.append(l)
        self.weights = {}
        for feat, flat in model["weights"].items():
            self.weights[feat] = (tuple(flat[0::2]), tuple(flat[1::2]))

    @classmethod
    def load(cls, path: str) -> "DepParser":
        with open(path, encoding="utf-8") as fh:
            return cls(json.load(fh))

    def _scores(self, feats):
        scores = [0.0] * len(self.classes)
        Wt = self.weights
        for f in feats:
            e = Wt.get(f)
            if e is not None:
                cs, ws = e
                for j in range(len(cs)):
                    scores[cs[j]] += ws[j]
        return scores

    def parse(self, words, upos, xpos):
        """-> [(head, deprel)] with 0-based heads and head = -1 for the root."""
        n = len(words)
        if n == 0:
            return []
        W = [w.lower() for w in words] + [ROOT_TOKEN]
        P = list(xpos) + [ROOT_TOKEN]
        st = State(n)
        moves, mlabels = self.moves, self.move_labels
        nc = len(self.classes)
        while not st.terminal():
            can_shift, can_left, can_right, at_root = st.valid_moves()
            scores = self._scores(parser_features(st, W, P))
            best = -1
            bs = 0.0
            for c in range(nc):
                m = moves[c]
                if m == SHIFT:
                    ok = can_shift
                elif m == LEFT:
                    ok = can_left and ((mlabels[c] == ROOT_LABEL) == at_root)
                else:
                    ok = can_right and mlabels[c] != ROOT_LABEL
                if ok and (best < 0 or scores[c] > bs):
                    best = c
                    bs = scores[c]
            st.apply(moves[best], mlabels[best])
        out = []
        for i in range(n):
            h = st.heads[i]
            out.append((-1 if h == n else h, st.labels[i]))
        return out


__all__ = ["DepParser", "State", "parser_features", "TEMPLATES", "make_classes", "parse_class",
           "SHIFT", "LEFT", "RIGHT", "ROOT_LABEL", "ROOT_TOKEN"]
