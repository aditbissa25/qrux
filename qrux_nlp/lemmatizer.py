"""Data-driven lemmatizer.

Model (learned by ``scripts/train_core.py`` from UD EWT + GUM, stored in ``models/lemma.json``):

* ``case``: for every (UPOS, word shape) pair, whether the lemma keeps the word's
  capitalisation (``PROPN|Title`` -> keep: "Paris"; ``NOUN|Title`` -> lower-case:
  sentence-initial "Students" -> "student"; ``NOUN|UPPER`` -> keep: "CPU").
* ``exceptions``: ``exceptions[UPOS][word] = lemma`` for training words the suffix
  rules get wrong - the irregular forms (went -> go, children -> child, better -> good,
  me -> I, 's -> be ...).
* ``rules``: ``rules[UPOS][suffix] = [strip, append]`` - an *edit script* learned per
  UPOS from word types: the majority edit among training words that end in ``suffix``
  (e.g. VERB ``"ies" -> [3, "y"]``: studies -> study; VERB ``"nning" -> [4, ""]``:
  planning -> plan; NOUN ``"s" -> [1, ""]``).  Only suffixes whose majority edit differs
  from that of the next-shorter suffix are stored (lossless pruning); the empty suffix
  ``""`` is the per-UPOS default.
* ``fallback`` (hand-written, used only when no learned suffix of length >= 2 matches):
  classic English rules -ies/-es/-s/-ied/-ed/-ing/-er/-est with consonant-doubling undo.

Lookup for (word, upos): case policy -> exception table -> longest matching learned
suffix -> fallback rules -> word itself.
"""

from __future__ import annotations

import json

VOWELS = frozenset("aeiou")


def ascii_lower(s: str) -> str:
    return "".join(chr(ord(c) + 32) if "A" <= c <= "Z" else c for c in s)


def word_shape_class(word: str) -> str:
    """Coarse capitalisation class using ASCII letters only."""
    up = lo = 0
    first_up = False
    for i, c in enumerate(word):
        if "A" <= c <= "Z":
            up += 1
            if i == 0:
                first_up = True
        elif "a" <= c <= "z":
            lo += 1
    if up == 0:
        return "lower"
    if lo == 0:
        return "UPPER" if up >= 2 else "Title"
    if first_up and up == 1:
        return "Title"
    return "Mixed"


def edit_script(word: str, lemma: str):
    """(strip, append) such that word[:len(word)-strip] + append == lemma."""
    p = 0
    m = min(len(word), len(lemma))
    while p < m and word[p] == lemma[p]:
        p += 1
    return len(word) - p, lemma[p:]


def apply_edit(word: str, strip: int, append: str) -> str:
    return word[: len(word) - strip] + append


def _undouble(stem: str) -> str:
    # "plann" -> "plan", "stopp" -> "stop" (but keep "ll", "ss", "zz", "ff": "fill", "pass")
    if len(stem) >= 3 and stem[-1] == stem[-2] and stem[-1] not in VOWELS and stem[-1] not in "lsfz":
        return stem[:-1]
    return stem


def fallback_lemma(w: str, upos: str) -> str:
    """Hand-written English inflection rules (used when no learned suffix rule applies)."""
    n = len(w)
    if upos in ("NOUN", "PROPN"):
        if n > 4 and w.endswith("ies"):
            return w[:-3] + "y"
        if n > 4 and (w.endswith("ches") or w.endswith("shes") or w.endswith("sses") or w.endswith("xes")):
            return w[:-2]
        if n > 3 and w.endswith("s") and not w.endswith("ss") and not w.endswith("us") and not w.endswith("is"):
            return w[:-1]
        return w
    if upos in ("VERB", "AUX"):
        if n > 4 and w.endswith("ies"):
            return w[:-3] + "y"
        if n > 4 and w.endswith("ied"):
            return w[:-3] + "y"
        if n > 4 and (w.endswith("ches") or w.endswith("shes") or w.endswith("sses") or w.endswith("xes")):
            return w[:-2]
        if n > 5 and w.endswith("ing"):
            return _undouble(w[:-3])
        if n > 4 and w.endswith("ed"):
            return _undouble(w[:-2])
        if n > 3 and w.endswith("s") and not w.endswith("ss"):
            return w[:-1]
        return w
    if upos in ("ADJ", "ADV"):
        if n > 5 and w.endswith("iest"):
            return w[:-4] + "y"
        if n > 4 and w.endswith("ier"):
            return w[:-3] + "y"
        if n > 5 and w.endswith("est"):
            return _undouble(w[:-3])
        if n > 4 and w.endswith("er"):
            return _undouble(w[:-2])
        return w
    return w


class Lemmatizer:
    def __init__(self, model: dict):
        self.meta = model.get("meta", {})
        self.case = model["case"]                 # "UPOS|shape" -> 1 (keep case) / 0 (lower)
        self.case_default = model.get("case_default", {})  # UPOS -> 0/1
        self.exceptions = model["exceptions"]     # UPOS -> {word: lemma}
        self.rules = model["rules"]               # UPOS -> {suffix: [strip, append]}
        self.max_suffix = int(model["max_suffix"])
        self.min_fallback_len = int(model.get("min_fallback_suffix", 2))
        self.stopwords = frozenset(model.get("stopwords", []))

    @classmethod
    def load(cls, path: str) -> "Lemmatizer":
        with open(path, encoding="utf-8") as fh:
            return cls(json.load(fh))

    def keep_case(self, word: str, upos: str) -> bool:
        key = upos + "|" + word_shape_class(word)
        v = self.case.get(key)
        if v is None:
            v = self.case_default.get(upos, 0)
        return v == 1

    def lemmatize(self, word: str, upos: str) -> str:
        w = word if self.keep_case(word, upos) else word.lower()
        exc = self.exceptions.get(upos)
        if exc is not None:
            lem = exc.get(w)
            if lem is not None:
                return lem
        rules = self.rules.get(upos)
        if rules is not None:
            n = len(w)
            k = min(n, self.max_suffix)
            while k >= 0:
                r = rules.get(w[n - k:] if k > 0 else "")
                if r is not None and r[0] < n:
                    if k < self.min_fallback_len:
                        fb = fallback_lemma(w, upos)
                        if fb != w:
                            return fb
                    return apply_edit(w, r[0], r[1])
                k -= 1
        return fallback_lemma(w, upos)

    def is_stop(self, word: str) -> bool:
        return word.lower() in self.stopwords


__all__ = ["Lemmatizer", "edit_script", "apply_edit", "word_shape_class", "fallback_lemma"]
