"""Linguistic core: tokenizer -> POS tagger -> lemmatizer -> dependency parser.

``CoreNLP.load(models_dir).process(text)``
returns ``{"tokens": [...], "timings": {...}}`` where every token is
``{i, text, start, end, lemma, upos, xpos, head, deprel, is_stop}`` (head = -1 for the
root) and timings are wall-clock milliseconds per stage.
"""

from __future__ import annotations

import os
import time

from .depparse import DepParser
from .lemmatizer import Lemmatizer
from .tagger import Tagger
from .tokenizer import tokenize


def _ms():
    return time.perf_counter() * 1000.0


class CoreNLP:
    def __init__(self, tagger: Tagger, lemmatizer: Lemmatizer, parser: DepParser):
        self.tagger = tagger
        self.lemmatizer = lemmatizer
        self.parser = parser

    @classmethod
    def load(cls, models_dir: str) -> "CoreNLP":
        return cls(Tagger.load(os.path.join(models_dir, "tagger.json")),
                   Lemmatizer.load(os.path.join(models_dir, "lemma.json")),
                   DepParser.load(os.path.join(models_dir, "depparse.json")))

    def process(self, text: str) -> dict:
        t0 = _ms()
        toks = tokenize(text)
        t1 = _ms()
        words = [t["text"] for t in toks]
        tags = self.tagger.tag(words)
        t2 = _ms()
        lemmas = [self.lemmatizer.lemmatize(w, u) for w, (u, _x) in zip(words, tags)]
        t3 = _ms()
        arcs = self.parser.parse(words, [u for u, _ in tags], [x for _, x in tags])
        t4 = _ms()
        tokens = []
        for i, t in enumerate(toks):
            tokens.append({"i": i, "text": t["text"], "start": t["start"], "end": t["end"],
                           "lemma": lemmas[i], "upos": tags[i][0], "xpos": tags[i][1],
                           "head": arcs[i][0], "deprel": arcs[i][1],
                           "is_stop": self.lemmatizer.is_stop(t["text"])})
        return {"tokens": tokens,
                "timings": {"tokenize": t1 - t0, "tag": t2 - t1, "lemmatize": t3 - t2, "parse": t4 - t3}}


__all__ = ["CoreNLP"]
