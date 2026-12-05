"""Feature extraction for question classification.

Feature groups (each can be switched off for ablation studies):

  bow    surface word unigrams + bigrams (lower-cased, digits -> <num>)
  lemma  lemma unigrams + bigrams (stop words dropped except wh-words / auxiliaries /
         modals), first lemma, wh-word + its position, modal verbs, question mark,
         length bucket, numbers / math symbols / number+unit patterns
  pos    Penn POS-tag bigrams, first tag
  dep    dependency features: root lemma + POS, root dependents (obj, nsubj, advmod,
         mark, case, ...), head-relation-dependent triples for the root's children,
         NP coordination under the object, prepositions with their heads, wh-word
         relation, imperative detection, passive / copular constructions
  cfg    category of the question-grammar frame that fired (cfg=comparison, ...)
  cue    semantic cue lexicon: verb / noun classes derived from the TRAINING data by
         the log-odds ratio with an informative Dirichlet prior (Monroe et al. 2008)

All features are binary except ``cue_z=<label>`` (summed cue z-scores / 10, capped).
"""
from __future__ import annotations

import math

from .syntax import base_rel, children, WH_TAGS

LABELS = ["definition", "explanation", "comparison", "application"]
FEATURE_GROUPS = ["bow", "lemma", "pos", "dep", "cfg", "cue"]
GROUP_INFO = {
    "bow": "surface word unigrams + bigrams",
    "lemma": "lemma n-grams, wh-word, modals, numbers, length",
    "pos": "POS-tag bigrams",
    "dep": "dependency relations around the root, coordination, imperative",
    "cfg": "question-grammar (CFG) frame category",
    "cue": "cue lexicon (log-odds, informative Dirichlet prior)",
}
ROOT_DEP_RELS = {"obj", "dobj", "iobj", "nsubj", "csubj", "expl", "advmod", "mark", "case", "cop",
                 "aux", "obl", "xcomp", "ccomp", "advcl", "attr", "nmod", "conj", "cc", "acl", "compound"}
MATH_TOKENS = {"=", "+", "*", "/", "^", "<", ">", "×", "÷", "≤", "≥", "√",
               "∑", "∫", "π", "%", "<=", ">=", "==", "!=", "->", "→"}
CONTENT_UPOS_UNIT = {"NOUN", "PROPN", "SYM", "X"}
CUE_Z_CAP = 30.0


def has_digit(s):
    for ch in s:
        if "0" <= ch <= "9":
            return True
    return False


def norm_word(t):
    return "<num>" if has_digit(t["text"]) else t["text"].lower()


def norm_lemma(t):
    if has_digit(t["text"]):
        return "<num>"
    return (t["lemma"] or t["text"]).lower()


def is_punct(t):
    return t["upos"] == "PUNCT"


def keep_lemma(t):
    if is_punct(t):
        return False
    if not t["is_stop"]:
        return True
    return t["xpos"] in WH_TAGS or t["upos"] == "AUX" or t["xpos"] == "MD"


def length_bucket(n):
    if n <= 4:
        return "xs"
    if n <= 8:
        return "s"
    if n <= 14:
        return "m"
    if n <= 22:
        return "l"
    return "xl"


def find_root(tokens):
    for t in tokens:
        if t["head"] == -1:
            return t["i"]
    return 0 if tokens else -1


def is_math(t):
    s = t["text"]
    return s in MATH_TOKENS or ("=" in s and len(s) > 1) or t["upos"] == "SYM" and s not in ("$", "#", "@", "&", "-", "'", '"')


def first_word_index(tokens):
    for t in tokens:
        if not is_punct(t):
            return t["i"]
    return -1


def is_imperative(tokens, kids, root):
    """Root is a base-form verb (VB) at the start of the sentence, without a subject
    (only adverbs / punctuation / interjections may precede it)."""
    if root < 0:
        return False
    r = tokens[root]
    if r["xpos"] != "VB":
        return False
    for c in kids[root]:
        if base_rel(tokens[c]["deprel"]) in ("nsubj", "csubj", "expl"):
            return False
    for k in range(root):
        t = tokens[k]
        if not (is_punct(t) or t["upos"] in ("ADV", "INTJ", "NUM", "X", "SYM") or t["xpos"] in ("LS", "RB")):
            return False
    return True


def extract_features(tokens, cfg, lexicon=None, groups=None):
    """Return an ordered dict feature -> value for one analysed question."""
    if groups is None:
        groups = FEATURE_GROUPS
    g = set(groups)
    f = {}
    words = [t for t in tokens if not is_punct(t)]
    n_words = len(words)
    first = first_word_index(tokens)
    root = find_root(tokens)
    kids = children(tokens)

    # ------------------------------------------------------------------ bow --
    if "bow" in g:
        seq = ["<s>"] + [norm_word(t) for t in words]
        for w in seq[1:]:
            f["w=" + w] = 1.0
        for a, b in zip(seq, seq[1:]):
            f["w2=" + a + "_" + b] = 1.0

    # ---------------------------------------------------------------- lemma --
    if "lemma" in g:
        seq = ["<s>"] + [norm_lemma(t) for t in tokens if keep_lemma(t)]
        for w in seq[1:]:
            f["l=" + w] = 1.0
        for a, b in zip(seq, seq[1:]):
            f["l2=" + a + "_" + b] = 1.0
        if first >= 0:
            f["first=" + norm_lemma(tokens[first])] = 1.0
        wh = -1
        for t in tokens:
            if t["xpos"] in WH_TAGS:
                wh = t["i"]
                break
        if wh >= 0:
            f["wh=" + norm_lemma(tokens[wh])] = 1.0
            f["wh_at=" + ("start" if wh == first else "inside")] = 1.0
        else:
            f["wh=none"] = 1.0
        for t in tokens:
            if t["xpos"] == "MD":
                f["modal=" + norm_lemma(t)] = 1.0
        if any(t["text"] == "?" for t in tokens):
            f["qmark"] = 1.0
        f["len=" + length_bucket(n_words)] = 1.0
        n_num = sum(1 for t in tokens if has_digit(t["text"]) or t["upos"] == "NUM")
        if n_num:
            f["num"] = 1.0
            f["num_n=" + ("1" if n_num == 1 else "2" if n_num == 2 else "3+")] = 1.0
        if any(is_math(t) for t in tokens):
            f["math"] = 1.0
        for k in range(len(tokens) - 1):
            if has_digit(tokens[k]["text"]) and tokens[k + 1]["upos"] in CONTENT_UPOS_UNIT:
                f["num_unit"] = 1.0
                break

    # ------------------------------------------------------------------ pos --
    if "pos" in g:
        tags = ["<s>"] + [t["xpos"] for t in tokens] + ["</s>"]
        for a, b in zip(tags, tags[1:]):
            f["p2=" + a + "_" + b] = 1.0
        if first >= 0:
            f["p1=" + tokens[first]["xpos"]] = 1.0

    # ------------------------------------------------------------------ dep --
    if "dep" in g and root >= 0:
        r = tokens[root]
        rl = norm_lemma(r)
        f["root=" + rl] = 1.0
        f["root_pos=" + r["xpos"]] = 1.0
        f["root_at=" + ("start" if root == first else "inside")] = 1.0
        for c in kids[root]:
            ct = tokens[c]
            rel = base_rel(ct["deprel"])
            if rel == "punct":
                continue
            cl = norm_lemma(ct)
            if rel in ROOT_DEP_RELS:
                f["rd=" + rel + ":" + cl] = 1.0
            f["rrel=" + rel] = 1.0
            f["dt=" + rl + "|" + rel + "|" + cl] = 1.0
        if is_imperative(tokens, kids, root):
            f["imperative"] = 1.0
        for t in tokens:
            if t["upos"] in ("NOUN", "PROPN"):
                for c in kids[t["i"]]:
                    ct = tokens[c]
                    if base_rel(ct["deprel"]) == "conj" and ct["upos"] in ("NOUN", "PROPN", "ADJ"):
                        f["coord_np"] = 1.0
                        if t["head"] == root and base_rel(t["deprel"]) in ("obj", "dobj", "obl", "nmod", "nsubj", "attr", "iobj"):
                            f["coord_obj"] = 1.0
                        break
            if t["upos"] in ("ADJ",) and base_rel(t["deprel"]) == "amod":
                for c in kids[t["i"]]:
                    if base_rel(tokens[c]["deprel"]) == "conj" and tokens[c]["upos"] == "ADJ":
                        f["coord_adj"] = 1.0
        for c in kids[root]:
            if base_rel(tokens[c]["deprel"]) == "conj" and (tokens[c]["xpos"].startswith("VB") or tokens[c]["upos"] == "VERB"):
                f["coord_verb"] = 1.0
                break
        for t in tokens:
            if base_rel(t["deprel"]) == "case" and t["upos"] == "ADP":
                pl = norm_lemma(t)
                f["prep=" + pl] = 1.0
                h = t["head"]
                if 0 <= h < len(tokens):
                    hh = tokens[h]["head"]
                    if 0 <= hh < len(tokens):
                        f["prep_head=" + pl + ":" + norm_lemma(tokens[hh])] = 1.0
        for t in tokens:
            if t["xpos"] in WH_TAGS:
                f["wh_rel=" + base_rel(t["deprel"])] = 1.0
                h = t["head"]
                if 0 <= h < len(tokens):
                    f["wh_head=" + norm_lemma(t) + ":" + norm_lemma(tokens[h])] = 1.0
                break
        if any((t["deprel"] or "").endswith(":pass") for t in tokens):
            f["passive"] = 1.0
        for c in kids[root]:
            if base_rel(tokens[c]["deprel"]) == "cop":
                f["copular"] = 1.0
                break

    # ------------------------------------------------------------------ cfg --
    if "cfg" in g and cfg is not None:
        if cfg.get("matched"):
            cat = cfg.get("category")
            f["cfg=" + (cat if cat else "nocat")] = 1.0
            cats = []
            for fr in cfg.get("frames") or []:
                if fr["category"] not in cats:
                    cats.append(fr["category"])
            if len(cats) > 1:
                f["cfg_multi"] = 1.0
        else:
            f["cfg=none"] = 1.0

    # ------------------------------------------------------------------ cue --
    if "cue" in g and lexicon:
        verbs = lexicon["verbs"]
        nouns = lexicon["nouns"]
        zsum = [0.0] * len(LABELS)
        vhit = [False] * len(LABELS)
        nhit = [False] * len(LABELS)
        for t in tokens:
            lem = (t["lemma"] or t["text"]).lower()
            isv = t["upos"] in ("VERB", "AUX") or t["xpos"].startswith("VB")
            isn = t["upos"] in ("NOUN", "PROPN")
            for k, lab in enumerate(LABELS):
                if isv and lem in verbs[lab]:
                    vhit[k] = True
                    zsum[k] += verbs[lab][lem]
                elif isn and lem in nouns[lab]:
                    nhit[k] = True
                    zsum[k] += nouns[lab][lem]
        for k, lab in enumerate(LABELS):
            if vhit[k]:
                f["cue_v=" + lab] = 1.0
            if nhit[k]:
                f["cue_n=" + lab] = 1.0
            if zsum[k] > 0:
                f["cue_z=" + lab] = round6(min(zsum[k], CUE_Z_CAP) / 10.0)
        if root >= 0:
            rl = (tokens[root]["lemma"] or tokens[root]["text"]).lower()
            for lab in LABELS:
                if rl in verbs[lab] or rl in nouns[lab]:
                    f["cue_root=" + lab] = 1.0
        for t in tokens:
            if not t["is_stop"] and not is_punct(t):
                fl = (t["lemma"] or t["text"]).lower()
                for lab in LABELS:
                    if fl in verbs[lab] or fl in nouns[lab]:
                        f["cue_first=" + lab] = 1.0
                break
    return f


def round6(x):
    """Round to 6 decimals reproducibly:
    floor(x * 1e6 + 0.5) / 1e6 (x is non-negative here)."""
    return math.floor(x * 1e6 + 0.5) / 1e6


# --------------------------------------------------------------------------
# Cue lexicon (training time only): log-odds ratio with informative Dirichlet
# prior, Monroe, Colaresi & Quinn (2008), "Fightin' Words", eq. 22.
# --------------------------------------------------------------------------
def cue_units(tokens):
    """(lemma, kind) units of one question; kind = 'verb' | 'noun'."""
    units = []
    for t in tokens:
        if has_digit(t["text"]):
            continue
        lem = (t["lemma"] or t["text"]).lower()
        if not lem or not any(ch.isalpha() for ch in lem):
            continue
        if t["upos"] == "VERB" or (t["xpos"].startswith("VB") and t["upos"] != "AUX"):
            units.append((lem, "verb"))
        elif t["upos"] in ("NOUN",):
            units.append((lem, "noun"))
    return units


def build_cue_lexicon(docs, labels=LABELS, z_min=1.96, min_count=3, top_k=40):
    """docs: list of (tokens, label).  Counts are document frequencies of each
    (lemma, kind) unit; the prior is the pooled corpus counts (alpha_w = y_w).

    For label i against the rest j:
        delta_w = log((y_wi + a_w) / (n_i + a0 - y_wi - a_w))
                - log((y_wj + a_w) / (n_j + a0 - y_wj - a_w))
        var_w  ~= 1 / (y_wi + a_w) + 1 / (y_wj + a_w)
        z_w     = delta_w / sqrt(var_w)
    Units with z >= z_min and y_wi >= min_count are kept (top_k per label & kind).
    """
    per_label = {lab: {} for lab in labels}
    total = {}
    for tokens, lab in docs:
        seen = set(cue_units(tokens))
        for u in seen:
            per_label[lab][u] = per_label[lab].get(u, 0) + 1
            total[u] = total.get(u, 0) + 1
    a0 = float(sum(total.values()))
    n_all = a0
    lex = {"verbs": {}, "nouns": {}}
    details = {"verbs": {}, "nouns": {}}
    for lab in labels:
        counts = per_label[lab]
        n_i = float(sum(counts.values()))
        n_j = n_all - n_i
        scored = {"verb": [], "noun": []}
        for u in sorted(total):
            a_w = float(total[u])
            y_i = float(counts.get(u, 0))
            y_j = a_w - y_i
            d = math.log((y_i + a_w) / (n_i + a0 - y_i - a_w)) - math.log((y_j + a_w) / (n_j + a0 - y_j - a_w))
            var = 1.0 / (y_i + a_w) + 1.0 / (y_j + a_w)
            z = d / math.sqrt(var)
            if z >= z_min and y_i >= min_count:
                scored[u[1]].append((u[0], z, int(y_i), int(a_w)))
        for kind, key in (("verb", "verbs"), ("noun", "nouns")):
            lst = sorted(scored[kind], key=lambda x: (-x[1], x[0]))[:top_k]
            lex[key][lab] = {w: round(z, 6) for (w, z, _, _) in lst}
            details[key][lab] = [[w, round(z, 6), yi, tot] for (w, z, yi, tot) in lst]
    return lex, details


def lexicon_from_json(obj):
    """classifier.json stores {verbs:{label:[[lemma,z,count,total],...]}, nouns:{...}}."""
    lex = {"verbs": {}, "nouns": {}}
    for key in ("verbs", "nouns"):
        for lab in LABELS:
            lex[key][lab] = {row[0]: float(row[1]) for row in obj[key].get(lab, [])}
    return lex
