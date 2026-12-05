"""Train the data-driven lemmatizer on UD EWT+GUM train and export models/lemma.json.

    python scripts/train_lemmatizer.py

Steps
1. Casing policy: for every (UPOS, shape) count how often the gold lemma keeps the
   word's capitalisation vs. is lower-cased; keep case where that is the majority.
2. Edit-script rules: for each UPOS and each word *type* (case-normalised word, majority
   lemma) compute the edit script (strip k chars, append s).  For every suffix of length
   0..MAX_SUFFIX accumulate edit-script counts; keep the majority edit of each suffix with
   support >= MIN_SUPPORT types, and store it only if it differs from the majority edit of
   the next-shorter suffix (lossless pruning).
3. Exceptions: every training type whose rule prediction is wrong is stored verbatim.
4. Stop-words: words whose majority tag is a closed class (ADP AUX CCONJ DET PART PRON
   SCONJ, or XPOS WDT WP WP$ WRB EX MD PDT RP TO) with >= 5 occurrences.
Hyper-parameters (MAX_SUFFIX, MIN_SUPPORT) are chosen on the dev set.
"""

from __future__ import annotations

import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core_common import MODELS_DIR, dump_json, load_bank, load_split, log, now_iso, update_report  # noqa: E402

from qrux_nlp.lemmatizer import Lemmatizer, apply_edit, edit_script, word_shape_class  # noqa: E402

CLOSED_UPOS = {"ADP", "AUX", "CCONJ", "DET", "PART", "PRON", "SCONJ"}
CLOSED_XPOS = {"WDT", "WP", "WP$", "WRB", "EX", "MD", "PDT", "RP", "TO"}


def build_model(train, max_suffix=7, min_support=2):
    # 1. casing policy
    case_counts = collections.defaultdict(lambda: [0, 0])  # key -> [lower, keep]
    upos_case = collections.defaultdict(lambda: [0, 0])
    for s in train:
        for w in s.words:
            f, l, u = w["form"], w["lemma"], w["upos"]
            if f.lower() == f:
                continue  # uninformative for case
            key = u + "|" + word_shape_class(f)
            # does the lemma start like the word (case kept) or like the lower-cased word?
            keep = l[:1] == f[:1] and l[:1] != l[:1].lower()
            case_counts[key][1 if keep else 0] += 1
            upos_case[u][1 if keep else 0] += 1
    case = {k: (1 if v[1] > v[0] else 0) for k, v in sorted(case_counts.items())}
    case_default = {u: (1 if v[1] > v[0] else 0) for u, v in sorted(upos_case.items())}

    def keep(word, upos):
        v = case.get(upos + "|" + word_shape_class(word))
        if v is None:
            v = case_default.get(upos, 0)
        return v == 1

    # word types with majority lemma
    type_lemmas = collections.defaultdict(collections.Counter)
    for s in train:
        for w in s.words:
            f, l, u = w["form"], w["lemma"], w["upos"]
            if l == "_":
                continue
            nw = f if keep(f, u) else f.lower()
            type_lemmas[(u, nw)][l] += 1
    types = {}
    for key in sorted(type_lemmas):
        c = type_lemmas[key]
        best = sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        types[key] = best

    # 2. suffix rules
    suffix_counts = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    for (u, w), lem in types.items():
        e = edit_script(w, lem)
        n = len(w)
        for k in range(0, min(n, max_suffix) + 1):
            suffix_counts[u][w[n - k:] if k else ""][e] += 1

    rules = {}
    for u in sorted(suffix_counts):
        best = {}
        for suf, cnt in suffix_counts[u].items():
            tot = sum(cnt.values())
            if suf and tot < min_support:
                continue
            e = sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))[0][0]
            best[suf] = e
        kept = {}
        for suf in sorted(best, key=lambda s: (len(s), s)):
            e = best[suf]
            if suf == "":
                kept[suf] = [e[0], e[1]]
                continue
            # parent = longest proper suffix that is present in best
            parent = None
            for k in range(len(suf) - 1, -1, -1):
                p = suf[len(suf) - k:] if k else ""
                if p in best:
                    parent = best[p]
                    break
            if parent != e:
                kept[suf] = [e[0], e[1]]
        rules[u] = kept

    model = {
        "case": case,
        "case_default": case_default,
        "exceptions": {},
        "rules": rules,
        "max_suffix": max_suffix,
        "min_fallback_suffix": 2,
        "stopwords": [],
    }
    # 3. exceptions: types the rules get wrong
    lm = Lemmatizer(model)
    exceptions = collections.defaultdict(dict)
    for (u, w), lem in types.items():
        if lm.lemmatize(w, u) != lem:
            exceptions[u][w] = lem
    model["exceptions"] = {u: dict(sorted(d.items())) for u, d in sorted(exceptions.items())}

    # 4. stopwords
    word_tags = collections.defaultdict(collections.Counter)
    for s in train:
        for w in s.words:
            word_tags[w["form"].lower()][(w["upos"], w["xpos"])] += 1
    stop = []
    for word, c in word_tags.items():
        tot = sum(c.values())
        if tot < 5 or not any(ch.isalpha() for ch in word):
            continue
        (u, x), _ = sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        if u in CLOSED_UPOS or x in CLOSED_XPOS:
            stop.append(word)
    model["stopwords"] = sorted(stop)
    return model


def evaluate(lm, sents, upos_seqs=None):
    ok = tot = 0
    for si, s in enumerate(sents):
        for i, w in enumerate(s.words):
            u = w["upos"] if upos_seqs is None else upos_seqs[si][i]
            if lm.lemmatize(w["form"], u) == w["lemma"]:
                ok += 1
            tot += 1
    return ok / tot


def main():
    train = load_split("train")
    dev = load_split("dev")
    log("train sentences", len(train))
    best = None
    for max_suffix in (5, 6, 7, 8):
        for min_support in (1, 2, 3):
            m = build_model(train, max_suffix, min_support)
            acc = evaluate(Lemmatizer(m), dev)
            log(f"max_suffix={max_suffix} min_support={min_support} dev_acc={acc:.4f}")
            if best is None or acc > best[0] + 1e-12:
                best = (acc, max_suffix, min_support)
    acc, max_suffix, min_support = best
    log("best", best)
    model = build_model(train, max_suffix, min_support)
    lm = Lemmatizer(model)
    res = {"dev_acc_gold_upos": round(acc, 6)}
    for bank in ("ewt", "gum"):
        res[f"{bank}_test_acc_gold_upos"] = round(evaluate(lm, load_bank(bank, "test")), 6)
    n_rules = sum(len(v) for v in model["rules"].values())
    n_exc = sum(len(v) for v in model["exceptions"].values())
    model = {
        "meta": {
            "model": "suffix edit-script lemmatizer + exception table",
            "training_data": "UD_English-EWT train + UD_English-GUM train",
            "training_sentences": len(train),
            "max_suffix": max_suffix,
            "min_support": min_support,
            "rules": n_rules,
            "exceptions": n_exc,
            "stopwords": len(model["stopwords"]),
            "accuracy_gold_upos": res,
            "created": now_iso(),
        },
        **model,
    }
    path = os.path.join(MODELS_DIR, "lemma.json")
    # reload exported JSON for the official evaluation (contract)
    size = dump_json(model, path)
    lm = Lemmatizer.load(path)
    for bank in ("ewt", "gum"):
        res[f"{bank}_test_acc_gold_upos"] = round(evaluate(lm, load_bank(bank, "test")), 6)
    log("results", res, "rules", n_rules, "exceptions", n_exc, "size", size)
    update_report("lemmatizer", {
        **res, "rules": n_rules, "exceptions": n_exc, "max_suffix": max_suffix,
        "min_support": min_support, "stopwords": len(model["stopwords"]),
        "file_bytes": size, "training_sentences": len(train),
    })


if __name__ == "__main__":
    main()
