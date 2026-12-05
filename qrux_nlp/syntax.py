"""Syntactic helpers over the dependency parse: noun chunks, concepts, clauses.

All functions take the token dicts produced by the core pipeline
(``{i, text, start, end, lemma, upos, xpos, head, deprel, is_stop}``; ``head == -1``
for the root).
"""
from __future__ import annotations

# dependency relations (base label before ':') that attach a noun phrase to a predicate
NP_ROLE_DEPS = {"nsubj", "obj", "iobj", "obl", "nmod", "root", "conj", "appos", "attr",
                "pobj", "dobj", "csubj", "xcomp", "dep", "list", "orphan", "vocative"}
# left modifiers that belong inside a noun chunk
CHUNK_LEFT_DEPS = {"det", "amod", "compound", "nummod", "nmod:poss", "poss", "flat",
                   "case", "punct", "obl:npmod", "nmod:npmod", "goeswith"}
CHUNK_RIGHT_DEPS = {"flat", "compound", "goeswith", "nummod"}
NOMINAL = {"NOUN", "PROPN"}
QUESTION_FINAL = {".", "?", "!"}
WH_TAGS = {"WP", "WDT", "WRB", "WP$"}


def base_rel(deprel):
    d = deprel or ""
    k = d.find(":")
    return d if k < 0 else d[:k]


def children(tokens):
    kids = [[] for _ in tokens]
    for t in tokens:
        h = t["head"]
        if 0 <= h < len(tokens):
            kids[h].append(t["i"])
    return kids


def is_punct(t):
    return t["upos"] == "PUNCT"


def content_tokens(tokens):
    """Tokens that carry lexical content (not stop words, not punctuation/symbols)."""
    return [t for t in tokens if not t["is_stop"] and t["upos"] not in ("PUNCT", "SYM", "X")
            and any(ch.isalnum() for ch in t["text"])]


def subtree_span(tokens, kids, i):
    lo = hi = i
    stack = [i]
    while stack:
        j = stack.pop()
        if j < lo:
            lo = j
        if j > hi:
            hi = j
        stack.extend(kids[j])
    return lo, hi


def _chunk_left(tokens, kids, head):
    """Leftmost token of the chunk headed by `head`: absorb contiguous left
    modifiers (closest first) while their subtrees end right before the chunk."""
    left = head
    for c in sorted((c for c in kids[head] if c < head), reverse=True):
        lo, hi = subtree_span(tokens, kids, c)
        if hi != left - 1:
            break
        rel = tokens[c]["deprel"] or ""
        b = base_rel(rel)
        ok = rel in CHUNK_LEFT_DEPS or b in CHUNK_LEFT_DEPS
        if b == "punct":
            ok = tokens[c]["text"] in ("-", "'", "\u2019")
        elif b == "case":
            ok = tokens[c]["xpos"] == "POS"
        elif b == "advmod":
            ok = False
        if not ok:
            break
        left = lo
    return left


def noun_chunks(tokens):
    """Base noun phrases: a nominal head plus its contiguous left modifiers
    (det, amod, compound, nummod, possessor) and right flat/compound parts."""
    kids = children(tokens)
    chunks = []
    for t in tokens:
        if t["upos"] not in NOMINAL:
            continue
        rel = t["deprel"] or ""
        b = base_rel(rel)
        if b in ("compound", "flat", "goeswith") or rel in ("nmod:poss", "poss"):
            # part of a bigger chunk ... unless its head is not nominal
            h = t["head"]
            if 0 <= h < len(tokens) and tokens[h]["upos"] in NOMINAL:
                continue
        if b == "amod":
            continue
        start = _chunk_left(tokens, kids, t["i"])
        end = t["i"]
        for c in sorted(kids[t["i"]]):
            if c == end + 1 and (tokens[c]["deprel"] in CHUNK_RIGHT_DEPS or base_rel(tokens[c]["deprel"]) in CHUNK_RIGHT_DEPS):
                _, hi = subtree_span(tokens, kids, c)
                end = hi
        # do not start a chunk on punctuation
        while start < end and tokens[start]["upos"] == "PUNCT":
            start += 1
        chunks.append({
            "start": start,
            "end": end + 1,
            "head": t["i"],
            "text": _span_text(tokens, start, end + 1),
            "char_start": tokens[start]["start"],
            "char_end": tokens[end]["end"],
        })
    chunks.sort(key=lambda c: (c["start"], c["end"]))
    # drop chunks nested inside an earlier chunk
    out = []
    for c in chunks:
        if out and c["start"] < out[-1]["end"]:
            continue
        out.append(c)
    return out


def _span_text(tokens, a, b):
    s = ""
    for k in range(a, b):
        if k > a and tokens[k]["start"] > tokens[k - 1]["end"]:
            s += " "
        s += tokens[k]["text"]
    return s


def concept_text(tokens, chunk, instruction_words=frozenset()):
    """Chunk text without leading determiners / possessive pronouns and without
    instruction verbs mis-tagged into the chunk (``Define entropy`` -> ``entropy``),
    lower-cased."""
    a = chunk["start"]
    b = chunk["end"]
    while a < b - 1 and (tokens[a]["upos"] in ("DET", "PRON") or tokens[a]["deprel"] in ("det", "det:poss")
                         or tokens[a]["text"].lower() in instruction_words):
        a += 1
    return _span_text(tokens, a, b).lower()


CONTENT_FALLBACK_UPOS = ("NOUN", "PROPN", "VERB", "ADJ", "X")


def fallback_concepts(tokens, instruction_words=frozenset(), stopwords=frozenset()):
    """When the parse yields no noun chunk (very short or mis-tagged questions such as
    "What is overfitting?"), take maximal runs of content words that are neither
    instruction verbs, wh-words, auxiliaries nor stop words."""
    runs, cur = [], []
    for t in tokens:
        w = t["text"].lower()
        ok = (t["upos"] in CONTENT_FALLBACK_UPOS and t["xpos"] not in WH_TAGS and w not in instruction_words
              and w not in stopwords and any(ch.isalpha() for ch in w))
        if ok:
            cur.append(t)
        elif cur:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    return [_span_text(tokens, r[0]["i"], r[-1]["i"] + 1).lower() for r in runs]


def extract_concepts(tokens, chunks, generic_nouns, max_concepts=6, instruction_words=frozenset(), stopwords=frozenset()):
    """Key terms: chunks whose head fills a nominal argument slot.  Chunks consisting
    only of corpus-generic nouns (``difference``, ``role``, ... -- derived from the
    training corpus, see templates.json) are skipped unless nothing else is left."""
    good = []
    fallback = []
    for c in chunks:
        h = tokens[c["head"]]
        text = concept_text(tokens, c, instruction_words)
        if not text or not any(ch.isalpha() for ch in text) or text in instruction_words:
            continue
        # quantities ("3 times", "10 kg") are data of the question, not concepts
        if any(tokens[k]["upos"] == "NUM" or any(ch.isdigit() for ch in tokens[k]["text"])
               for k in range(c["start"], c["end"])):
            continue
        lem = (h["lemma"] or "").lower()
        mods = [tokens[k] for k in range(c["start"], c["end"])
                if k != c["head"] and tokens[k]["upos"] in ("NOUN", "PROPN", "ADJ", "NUM", "VERB", "X")]
        all_generic = lem in generic_nouns and all((m["lemma"] or "").lower() in generic_nouns for m in mods)
        if all_generic or base_rel(h["deprel"]) not in NP_ROLE_DEPS:
            if text not in fallback:
                fallback.append(text)
            continue
        if text not in good:
            good.append(text)
    res = good if good else fallback
    if not res and instruction_words:
        res = fallback_concepts(tokens, instruction_words, stopwords)
    return res[:max_concepts]


def _sentence_spans(tokens):
    spans = []
    a = 0
    n = len(tokens)
    for k, t in enumerate(tokens):
        if t["text"] in QUESTION_FINAL and k + 1 < n and tokens[k + 1]["text"] not in QUESTION_FINAL \
                and not (tokens[k + 1]["upos"] == "PUNCT"):
            spans.append((a, k + 1))
            a = k + 1
    if a < n:
        spans.append((a, n))
    return spans


def _first_word(tokens, a, b):
    for k in range(a, b):
        if tokens[k]["upos"] != "PUNCT":
            return k
    return -1


def _has_child(tokens, kids, i, rels):
    for c in kids[i]:
        if base_rel(tokens[c]["deprel"]) in rels:
            return True
    return False


def is_question_like(tokens, kids, a, b):
    """wh-question, yes/no question, imperative, or ends with '?'."""
    if b > a and tokens[b - 1]["text"] == "?":
        return True
    f = _first_word(tokens, a, b)
    if f < 0:
        return False
    t = tokens[f]
    if t["xpos"] in WH_TAGS:
        return True
    if t["upos"] == "AUX" or t["xpos"] == "MD":
        return True
    if t["xpos"] == "VB" and not _has_child(tokens, kids, f, {"nsubj", "csubj", "expl"}):
        return True
    return False


def split_clauses(tokens):
    """Split a (possibly compound) question into intent clauses.

    1. sentences (split after . ? ! when more text follows);
    2. inside a sentence, coordinated predicates: a `conj` child of the sentence root
       that is a verb and has its own complement, when the root also has its own
       complement ("Define TCP and explain its working");
    3. declarative context sentences are attached to the following question
       ("A firm wants ... . Suggest a method ...").
    Returns a list of (first_token, last_token_exclusive).
    """
    n = len(tokens)
    if n == 0:
        return []
    kids = children(tokens)
    comp_rels = {"obj", "obl", "ccomp", "xcomp", "advcl", "nsubj", "iobj", "advmod", "dobj", "nmod"}
    pieces = []  # (a, b, question_like)
    for (a, b) in _sentence_spans(tokens):
        roots = [k for k in range(a, b) if not (a <= tokens[k]["head"] < b)]
        cuts = [a]
        for r in roots:
            if tokens[r]["upos"] not in ("VERB", "AUX") and not tokens[r]["xpos"].startswith("VB"):
                continue
            if not _has_child(tokens, kids, r, comp_rels):
                continue
            for c in sorted(kids[r]):
                if base_rel(tokens[c]["deprel"]) != "conj" or not (a <= c < b) or c < r:
                    continue
                if not (tokens[c]["xpos"].startswith("VB") or tokens[c]["upos"] == "VERB"):
                    continue
                if not _has_child(tokens, kids, c, comp_rels):
                    continue
                lo, _ = subtree_span(tokens, kids, c)
                # include the coordinator ("and") in the new clause
                for cc in kids[c]:
                    if base_rel(tokens[cc]["deprel"]) in ("cc", "punct") and cc < c and cc < lo:
                        lo = cc
                if lo > cuts[-1]:
                    cuts.append(lo)
        cuts.append(b)
        for x, y in zip(cuts, cuts[1:]):
            if y > x:
                pieces.append([x, y, is_question_like(tokens, kids, x, y)])
    # attach declarative context to the next question-like piece
    merged = []
    pending = None
    for p in pieces:
        if not p[2]:
            if pending is None:
                pending = [p[0], p[1]]
            else:
                pending[1] = p[1]
            continue
        if pending is not None:
            merged.append((pending[0], p[1]))
            pending = None
        else:
            merged.append((p[0], p[1]))
    if pending is not None:
        if merged:
            merged[-1] = (merged[-1][0], pending[1])
        else:
            merged.append((pending[0], pending[1]))
    # skip clauses without any content word (e.g. a lone "Explain.")
    return merged
