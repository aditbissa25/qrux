"""Minimal CoNLL-U reader for the Universal Dependencies treebanks.

Used by the training / evaluation scripts and tests (not needed at inference time).

Conventions (see CONTRACT.md):
  * multiword-token lines (``1-2``) are kept only as surface-span information,
  * empty nodes (``8.1``) are skipped,
  * heads are converted to **0-based** indices with ``-1`` for the root.
"""

from __future__ import annotations


class Sentence:
    __slots__ = ("sent_id", "text", "words", "mwts", "_spans")

    def __init__(self, sent_id, text, words, mwts):
        self.sent_id = sent_id
        self.text = text
        self.words = words          # list of dicts: form, lemma, upos, xpos, head, deprel, misc
        self.mwts = mwts            # list of (first_word_index, last_word_index, surface)
        self._spans = None

    @property
    def forms(self):
        return [w["form"] for w in self.words]

    @property
    def upos(self):
        return [w["upos"] for w in self.words]

    @property
    def xpos(self):
        return [w["xpos"] for w in self.words]

    @property
    def heads(self):
        return [w["head"] for w in self.words]

    @property
    def deprels(self):
        return [w["deprel"] for w in self.words]

    def gold_token_spans(self):
        """Character spans (start, end) of the gold *words*, located in ``self.text``.

        Multiword tokens whose word forms concatenate to the surface string are split
        into their words (e.g. ``don't`` -> ``do`` + ``n't``); otherwise the whole
        surface token is a single gold span.  Returns ``None`` when the words cannot be
        aligned with the raw text (rare annotation quirks); such sentences are skipped
        by the tokenizer evaluation.
        """
        if self._spans is not None:
            return self._spans or None
        text = self.text or ""
        units = []  # (surface, [word forms] or None)
        mwt_at = {m[0]: m for m in self.mwts}
        i = 0
        n = len(self.words)
        while i < n:
            if i in mwt_at:
                a, b, surface = mwt_at[i]
                forms = [self.words[k]["form"] for k in range(a, b + 1)]
                units.append((surface, forms))
                i = b + 1
            else:
                units.append((self.words[i]["form"], None))
                i += 1
        spans = []
        pos = 0
        for surface, forms in units:
            while pos < len(text) and text[pos].isspace():
                pos += 1
            if text.startswith(surface, pos):
                start = pos
                end = pos + len(surface)
                if forms is not None and "".join(forms) == surface:
                    p = start
                    for f in forms:
                        spans.append((p, p + len(f)))
                        p += len(f)
                else:
                    spans.append((start, end))
                pos = end
            else:
                self._spans = []
                return None
        self._spans = spans
        return spans


def read_conllu(path):
    """Yield :class:`Sentence` objects from a .conllu file."""
    sents = []
    words, mwts = [], []
    text = None
    sent_id = None
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                if words:
                    sents.append(Sentence(sent_id, text, words, mwts))
                words, mwts, text, sent_id = [], [], None, None
                continue
            if line.startswith("#"):
                if line.startswith("# text ="):
                    text = line[len("# text ="):].strip()
                elif line.startswith("# sent_id ="):
                    sent_id = line[len("# sent_id ="):].strip()
                continue
            cols = line.split("\t")
            idx = cols[0]
            if "." in idx:
                continue  # empty node
            if "-" in idx:
                a, b = idx.split("-")
                # word indices are 1-based in the file; convert to 0-based
                mwts.append((int(a) - 1, int(b) - 1, cols[1]))
                continue
            head = cols[6]
            words.append({
                "form": cols[1],
                "lemma": cols[2],
                "upos": cols[3],
                "xpos": cols[4],
                "head": (int(head) - 1) if head not in ("_", "") else -1,
                "deprel": cols[7],
                "misc": cols[9],
            })
    if words:
        sents.append(Sentence(sent_id, text, words, mwts))
    return sents
