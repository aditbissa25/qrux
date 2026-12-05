"""Train the Qrux question classifier and mine the generation templates.

    python scripts/train_classifier.py

Steps (TRAIN split only -- data/test.jsonl is never read here):
  1. run the linguistic core + question CFG over every training question;
  2. corpus statistics for concept extraction: "generic nouns" (nouns spread over many
     subjects, e.g. *difference*, *role*), subject keyword profiles, concept
     co-occurrence, comparison partners, comparison aspects;
  3. transform templates: question frames mined from the training corpus by replacing
     the extracted concepts with {C1}/{C2} slots, plus the frames listed in
     data/annotation_guidelines.md (X/Y -> {C1}/{C2});
  4. stratified 5-fold cross-validation over the regularisation strength C (the cue
     lexicon is rebuilt inside every fold, so no fold sees its own held-out labels);
  5. ambiguity margin threshold and the CFG tie-break policy from out-of-fold predictions;
  6. final model on all training data -> models/classifier.json (weights rounded to
     6 decimals; both engines run on exactly these numbers) and models/templates.json.
"""
from __future__ import annotations

import collections
import json
import math
import os
import re
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from qrux_nlp.classifier import (LABELS, build_vocab, choose_margin_threshold, fit_softmax,  # noqa: E402
                                 predict_matrix, stratified_folds, to_matrix)
from qrux_nlp.earley import BLOOM_RANK  # noqa: E402
from qrux_nlp.features import FEATURE_GROUPS, build_cue_lexicon, extract_features, lexicon_from_json, norm_lemma  # noqa: E402
from qrux_nlp.pipeline import Engine  # noqa: E402
from qrux_nlp.syntax import content_tokens, extract_concepts, noun_chunks  # noqa: E402

MODELS = os.path.join(ROOT, "models")
C_GRID = [0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
BLOOM = {"definition": {"level": 1, "name": "Remember"},
         "explanation": {"level": 2, "name": "Understand"},
         "application": {"level": 3, "name": "Apply"},
         "comparison": {"level": 4, "name": "Analyze"}}


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def load(split):
    with open(os.path.join(ROOT, "data", split + ".jsonl"), encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def r6(x):
    return float(round(float(x), 6))


# ------------------------------------------------------------------ corpus mining --
def mine_generic_nouns(pres, items, min_subjects=7):
    """Nouns used across many different subjects are frame words, not concepts."""
    subj = collections.defaultdict(set)
    for pre, it in zip(pres, items):
        for t in pre["tokens"]:
            if t["upos"] == "NOUN":
                subj[(t["lemma"] or t["text"]).lower()].add(it["subject"])
    return sorted(w for w, s in subj.items() if len(s) >= min_subjects)


def mine_subjects(pres, items, top=25):
    """Keyword profile per subject: lemmas weighted by the log-odds of the subject vs the rest."""
    df_s = collections.defaultdict(collections.Counter)
    df = collections.Counter()
    n_s = collections.Counter()
    for pre, it in zip(pres, items):
        lem = set(norm_lemma(t) for t in content_tokens(pre["tokens"]) if t["upos"] in ("NOUN", "PROPN", "ADJ", "VERB"))
        lem = {w for w in lem if w != "<num>" and len(w) > 2}
        n_s[it["subject"]] += 1
        for w in lem:
            df_s[it["subject"]][w] += 1
            df[w] += 1
    N = len(items)
    out = {}
    for s in sorted(df_s):
        scored = []
        for w, c in df_s[s].items():
            if c < 2:
                continue
            p_in = (c + 0.5) / (n_s[s] + 1)
            p_out = (df[w] - c + 0.5) / (N - n_s[s] + 1)
            scored.append((w, math.log(p_in / p_out) * math.sqrt(c)))
        scored.sort(key=lambda x: (-x[1], x[0]))
        key = re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")
        out[key] = {"name": s, "keywords": [[w, r6(v)] for w, v in scored[:top] if v > 0]}
    return out


def surface(text, concept):
    k = text.lower().find(concept)
    return None if k < 0 else (k, k + len(concept))


def mine_templates(pres, items, concepts_list, guideline_frames, per_label=14):
    counts = {lab: collections.Counter() for lab in LABELS}
    examples = {}
    for pre, it, concepts in zip(pres, items, concepts_list):
        text = it["text"].strip()
        if not concepts or len(text.split()) > 16:
            continue
        spans = []
        for k, c in enumerate(concepts[:2]):
            sp = surface(text, c)
            if sp is None:
                break
            spans.append((sp, "{C%d}" % (k + 1)))
        if not spans or len(spans) != min(2, len(concepts)):
            continue
        spans.sort()
        if len(spans) == 2 and spans[0][0][1] > spans[1][0][0]:
            continue
        tpl, p = "", 0
        for (a, b), slot in spans:
            tpl += text[p:a] + slot
            p = b
        tpl += text[p:]
        # a reusable frame: no digits, formulas or lists, short, and at most one content
        # word outside the slots that is not a stop word or a corpus-generic noun
        rest = re.sub(r"\{C\d\}", " ", tpl)
        if re.search(r"[0-9=+*/^%(),;:]", rest) or len(rest.split()) > 9:
            continue
        words = [w for w in re.findall(r"[a-z]+", rest.lower())]
        leftover = [w for w in words if w not in STOP_WORDS and w not in GENERIC_FRAME_WORDS
                    and w not in FRAME_VERBS]
        if len(leftover) > 1:
            continue
        if re.search(r"(?<!^)\b[A-Z][A-Za-z]*", re.sub(r"\{C\d\}", "", tpl).strip()[1:]):
            continue
        tpl = re.sub(r"\s+", " ", tpl).strip()
        # the frame must open with the instruction, and an auxiliary needs its main verb
        if tpl.startswith("{") or re.search(r"(?i)\b(does|do|did|can|could|would|will)\s+(?:a |an |the )?\{C\d\}\s*[?.]?$", tpl):
            continue
        if not tpl.endswith(("?", ".")):
            tpl += "?" if re.match(r"(?i)(what|why|how|which|is|are|can|does|do|when|where)\b", tpl) else "."
        counts[it["label"]][tpl] += 1
        examples.setdefault(tpl, text)
    out = {}
    for lab in LABELS:
        lst = [{"t": t, "slots": sorted(set(re.findall(r"\{(C\d|DOMAIN)\}", t))), "count": c, "source": "corpus"}
               for t, c in sorted(counts[lab].items(), key=lambda x: (-x[1], x[0]))]
        lst = [x for x in lst if "C1" in x["slots"]][:per_label]
        seen = {x["t"].lower() for x in lst}
        for t in guideline_frames.get(lab, []):
            if t.lower() not in seen:
                lst.append({"t": t, "slots": sorted(set(re.findall(r"\{(C\d|DOMAIN)\}", t))), "count": 0,
                            "source": "annotation guidelines"})
                seen.add(t.lower())
        out[lab] = lst
    return out, examples


GENERIC_FRAME_WORDS = set()
STOP_WORDS = set()
FRAME_VERBS = set()   # task verbs of the cue lexicon (define, explain, compare, calculate ...)


def guideline_frames():
    """Frames from data/annotation_guidelines.md: the 'typical surface forms' column of the
    category table and the 'Rewrite frames' list (X -> {C1}, Y -> {C2}, Z -> {DOMAIN})."""
    path = os.path.join(ROOT, "data", "annotation_guidelines.md")
    out = {lab: [] for lab in LABELS}

    def add(lab, f):
        f = f.strip()
        if "X" not in f or "…" in f or "..." in f:
            return
        alts = [f]
        m = re.search(r"(\w+)/(\w+)", f)
        if m:
            alts = [f.replace(m.group(0), m.group(1)), f.replace(m.group(0), m.group(2))]
        for a in alts:
            a = re.sub(r"\bX\b", "{C1}", a)
            a = re.sub(r"\bY\b", "{C2}", a)
            a = re.sub(r"\bZ\b", "{DOMAIN}", a)
            if a not in out[lab]:
                out[lab].append(a)

    for line in open(path, encoding="utf-8"):
        m = re.match(r"\|\s*`(\w+)`\s*\|[^|]*\|([^|]*)\|", line)
        if m and m.group(1) in LABELS:
            for f in m.group(2).split("·"):
                add(m.group(1), f)
        m = re.match(r"-\s*`(\w+)`:\s*(.+)$", line.strip())
        if m and m.group(1) in LABELS:
            add(m.group(1), m.group(2))
    return out


PROBES = [{"C1": "photosynthesis", "C2": "respiration", "DOMAIN": "Biology"},
          {"C1": "a binary search tree", "C2": "a hash table", "DOMAIN": "Data Structures"}]


def verify_templates(eng, templates):
    """Closed loop: keep a frame only if, filled with probe concepts, the question grammar
    recognises it and the classifier assigns the frame's own category."""
    from qrux_nlp.transform import fill
    out = {}
    for lab, lst in templates.items():
        keep = []
        for t in lst:
            if lab == "comparison" and "C2" not in t["slots"]:
                continue
            ok = True
            for pr in PROBES:
                a = eng.analyze(fill(t["t"], pr))
                if not a["cfg"]["matched"] or a["prediction"]["label"] != lab:
                    ok = False
                    break
            if ok:
                keep.append(t)
        out[lab] = keep
    return out


def coordinated_pairs(pre, gset):
    """Concept pairs joined by coordination in the dependency parse (X and/or Y): the chunk
    headed by Y is a `conj` dependent of the head of X's chunk."""
    from qrux_nlp.syntax import concept_text
    toks = pre["tokens"]
    by_head = {c["head"]: concept_text(toks, c) for c in pre["chunks"]}
    out = []
    for h, text in by_head.items():
        t = toks[h]
        if (t["deprel"] or "").split(":")[0] == "conj" and t["head"] in by_head:
            a_, b_ = by_head[t["head"]], text
            if a_ and b_ and a_ != b_ and not any(ch.isdigit() for ch in a_ + b_) \
                    and a_ not in gset and b_ not in gset:
                out.append((a_, b_))
    return out


def mine_cooc(items, pres, gset, top=8):
    pair = collections.defaultdict(collections.Counter)
    for it, pre in zip(items, pres):
        if it["label"] != "comparison":
            continue
        for a_, b_ in coordinated_pairs(pre, gset):
            pair[a_][b_] += 1
            pair[b_][a_] += 1
    cooc = {a: [[b, c] for b, c in sorted(cnt.items(), key=lambda x: (-x[1], x[0]))[:top]] for a, cnt in sorted(pair.items())}
    head = collections.defaultdict(collections.Counter)
    for a, cnt in pair.items():
        for b, c in cnt.items():
            head[a.split(" ")[-1]][b] += c
    cooc_head = {h: [[b, c] for b, c in sorted(cnt.items(), key=lambda x: (-x[1], x[0]))[:top]] for h, cnt in sorted(head.items())}
    return cooc, cooc_head


def surface_case(items, concepts_list):
    """Most frequent original spelling of each (lower-cased) concept: tcp -> TCP."""
    seen = collections.defaultdict(collections.Counter)
    for it, cs in zip(items, concepts_list):
        low = it["text"].lower()
        for c in cs:
            k = low.find(c)
            if k >= 0:
                seen[c][it["text"][k:k + len(c)]] += 1
    return {c: cnt.most_common(1)[0][0] for c, cnt in seen.items()}


def mine_related(concepts_list, top=8):
    rel = collections.defaultdict(collections.Counter)
    for cs in concepts_list:
        for a in cs:
            for b in cs:
                if a != b:
                    rel[a][b] += 1
    return {a: [[b, c] for b, c in sorted(cnt.items(), key=lambda x: (-x[1], x[0]))[:top]] for a, cnt in sorted(rel.items())}


ASPECT_RE = re.compile(r"(?i)\b(?:in terms of|on the basis of|with respect to|with reference to|based on|with regard to)\s+(?:their\s+|its\s+|the\s+)?([^.?;]+)")
COMPARE_THE_RE = re.compile(r"(?i)\bcompare\s+the\s+([a-z -]+?)\s+of\b")


def mine_aspects(items, top=10):
    per = collections.defaultdict(collections.Counter)
    for it in items:
        if it["label"] != "comparison":
            continue
        found = []
        m = ASPECT_RE.search(it["text"])
        if m:
            for part in re.split(r",|\band\b", m.group(1)):
                p = re.sub(r"^(?:their|its|the)\s+", "", part.strip().lower())
                if 2 < len(p) < 30 and len(p.split()) <= 3:
                    found.append(p)
        m2 = COMPARE_THE_RE.search(it["text"])
        if m2:
            found.append(m2.group(1).strip().lower())
        for a in found:
            key = re.sub(r"[^a-z0-9]+", "_", it["subject"].lower()).strip("_")
            per[key][a] += 1
            per["_global"][a] += 1
    return {k: [[a, c] for a, c in sorted(cnt.items(), key=lambda x: (-x[1], x[0]))[:top]] for k, cnt in sorted(per.items())}


BLUEPRINTS = {
    "definition": [
        {"title": "Formal definition", "guidance": "One precise sentence: what {C1} is, the class it belongs to (genus) and what sets it apart (differentia).", "slot": "{C1} is a ... that ..."},
        {"title": "Key characteristics", "guidance": "Three or four defining properties or components of {C1}.", "slot": "Characteristics of {C1}"},
        {"title": "Example", "guidance": "One concrete example of {C1} from {DOMAIN}.", "slot": "Example"},
        {"title": "Related terms", "guidance": "Terms that are often confused with or used alongside {C1}.", "slot": "Related terms", "kind": "related"},
    ],
    "explanation": [
        {"title": "Context", "guidance": "Introduce {C1} and state why the process or idea matters in {DOMAIN}.", "slot": "Introduction"},
        {"title": "Mechanism, step by step", "guidance": "Explain how or why {C1} works as an ordered sequence of steps or causes.", "slot": "1. ... 2. ... 3. ..."},
        {"title": "Causes and effects", "guidance": "Link each step to its cause and its consequence.", "slot": "Cause -> effect"},
        {"title": "Diagram", "guidance": "A labelled diagram or flowchart of {C1} earns marks in most explanation answers.", "slot": "Diagram of {C1}"},
        {"title": "Related ideas", "guidance": "Connect {C1} to the concepts it depends on.", "slot": "Related ideas", "kind": "related"},
    ],
    "comparison": [
        {"title": "Introduce both", "guidance": "One line each defining {C1} and {C2}.", "slot": "{C1}: ... / {C2}: ..."},
        {"title": "Comparison table", "guidance": "Compare {C1} and {C2} point by point; aspects mined from comparison questions in {DOMAIN}.", "slot": "Aspect | {C1} | {C2}", "kind": "aspects"},
        {"title": "Similarities", "guidance": "What {C1} and {C2} have in common.", "slot": "Both ..."},
        {"title": "Verdict", "guidance": "When to prefer {C1} over {C2}, and vice versa.", "slot": "Use {C1} when ...; use {C2} when ..."},
    ],
    "application": [
        {"title": "Given and required", "guidance": "List the data given and state exactly what must be found or built.", "slot": "Given: ... Required: ..."},
        {"title": "Method", "guidance": "Name the principle, formula or algorithm ({C1}) you will apply and why it fits.", "slot": "Approach"},
        {"title": "Step-by-step solution", "guidance": "Work through the steps, showing intermediate results and units.", "slot": "Step 1 ... Step n"},
        {"title": "Result and check", "guidance": "State the final answer clearly and check it (units, limits, a sanity test).", "slot": "Answer"},
    ],
}
MARKS = {"by_level": {"1": 2, "2": 5, "3": 6, "4": 6}, "per_extra_clause": 2,
         "description": "Typical university marking: Remember 2, Understand 5, Apply 6, Analyze 6 marks; +2 per extra sub-question."}


# ------------------------------------------------------------------ training --
def featurize(pres, lexicon, groups):
    return [extract_features(p["tokens"], p["cfg"], lexicon, groups) for p in pres]


def cue_lexicon(pres, labels):
    lex, details = build_cue_lexicon([(p["tokens"], l) for p, l in zip(pres, labels)])
    return details  # json form: {verbs:{label:[[lemma,z,count,total]]}, nouns:{...}}


def cv_eval(pres, y_lab, C, groups, folds, k=5):
    y = np.array([LABELS.index(l) for l in y_lab])
    oof = np.zeros((len(y), len(LABELS)))
    for f in range(k):
        tr = np.where(folds != f)[0]
        te = np.where(folds == f)[0]
        lex_json = cue_lexicon([pres[i] for i in tr], [y_lab[i] for i in tr]) if "cue" in groups else None
        lex = lexicon_from_json(lex_json) if lex_json else None
        F_tr = featurize([pres[i] for i in tr], lex, groups)
        F_te = featurize([pres[i] for i in te], lex, groups)
        vocab = build_vocab(F_tr, min_df=2)
        W, b, _ = fit_softmax(to_matrix(F_tr, vocab), y[tr], len(LABELS), C)
        oof[te] = predict_matrix(to_matrix(F_te, vocab), W, b)
    acc = float((oof.argmax(1) == y).mean())
    return acc, oof


def train_final(pres, y_lab, C, groups):
    lex_json = cue_lexicon(pres, y_lab) if "cue" in groups else None
    lex = lexicon_from_json(lex_json) if lex_json else None
    F = featurize(pres, lex, groups)
    vocab = build_vocab(F, min_df=2)
    y = np.array([LABELS.index(l) for l in y_lab])
    W, b, info = fit_softmax(to_matrix(F, vocab), y, len(LABELS), C)
    return vocab, W, b, info, lex_json


def main():
    t_start = time.time()
    items = load("train")
    log("train questions:", len(items))
    eng = Engine(MODELS, require_classifier=False)
    pres = [eng.preprocess(it["text"], cache=True) for it in items]
    labels = [it["label"] for it in items]
    log("preprocessed (core + CFG)")

    generic = mine_generic_nouns(pres, items)
    GENERIC_FRAME_WORDS.update(generic)
    STOP_WORDS.update(json.load(open(os.path.join(MODELS, "lemma.json")))["stopwords"])
    _cue = cue_lexicon(pres, labels)
    for lab in LABELS:
        FRAME_VERBS.update(row[0] for row in _cue["verbs"].get(lab, []))
    for lab in LABELS:
        FRAME_VERBS.update(w for w in re.findall(r"[a-z]+", " ".join(guideline_frames().get(lab, [])).lower()))
    gset = set(generic)
    concepts = [extract_concepts(p["tokens"], noun_chunks(p["tokens"]), gset) for p in pres]
    subjects = mine_subjects(pres, items)
    frames = guideline_frames()
    # concepts depend on generic nouns -> recompute preprocessing with them
    eng.generic_nouns = gset

    groups = list(FEATURE_GROUPS)
    folds = stratified_folds([LABELS.index(l) for l in labels], k=5, seed=13)
    cv = []
    best = None
    for C in C_GRID:
        acc, oof = cv_eval(pres, labels, C, groups, folds)
        cv.append({"C": C, "cv_accuracy": r6(acc)})
        log(f"C={C:<6} 5-fold CV accuracy={acc:.4f}")
        if best is None or acc > best[1] + 1e-9:
            best = (C, acc, oof)
    C, cv_acc, oof = best
    log("chosen C =", C)

    # ambiguity threshold + CFG policy from out-of-fold predictions
    y = np.array([LABELS.index(l) for l in labels])
    from qrux_nlp.classifier import metrics as _metrics
    cv_metrics = _metrics(labels, [LABELS[k] for k in oof.argmax(1)])
    srt = np.sort(oof, axis=1)
    margins = (srt[:, -1] - srt[:, -2]).tolist()
    correct = (oof.argmax(1) == y).astype(int).tolist()
    thr, curve = choose_margin_threshold(margins, correct)
    cfg_lab = [p["cfg"]["category"] if p["cfg"]["matched"] else None for p in pres]
    amb = [i for i, m in enumerate(margins) if m < thr]
    ml_ok = sum(correct[i] for i in amb)
    cfg_ok = sum((cfg_lab[i] == labels[i]) if cfg_lab[i] else correct[i] for i in amb)
    use_cfg = cfg_ok > ml_ok
    log(f"ambiguity threshold={thr} ({len(amb)} OOF items below) ml_correct={ml_ok} cfg_override_correct={cfg_ok} -> cfg_when_ambiguous={use_cfg}")

    vocab, W, b, info, lex_json = train_final(pres, labels, C, groups)
    log("final model:", len(vocab), "features", info)
    idf_df = collections.Counter()
    for p in pres:
        for w in set(eng.lemma_vector_terms(p["tokens"])):
            idf_df[w] += 1
    clf = {
        "meta": {"created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "n_train": len(items), "C": C,
                 "cv_accuracy": r6(cv_acc), "cv_macro_f1": r6(cv_metrics["macro_f1"]), "cv_folds": 5, "cv": cv, "optimizer": "L-BFGS-B (scipy), full batch",
                 "objective": "sum -log p(y|x) + ||W||^2/(2C), bias unregularised", "features": len(vocab),
                 "fit": info, "seconds": round(time.time() - t_start, 1)},
        "labels": LABELS,
        "bloom": BLOOM,
        "feature_groups": groups,
        "vocab": vocab,
        "weights": [[r6(W[j, c]) for j in range(len(vocab))] for c in range(len(LABELS))],
        "bias": [r6(v) for v in b],
        "online_lr": 0.5,
        "cue_lexicon": lex_json,
        "ambiguity": {"threshold": thr, "target_accuracy": 0.70, "curve": curve},
        "decision": {"cfg_when_ambiguous": bool(use_cfg), "rule6": True,
                     "oof_ambiguous": len(amb), "oof_ml_correct": ml_ok, "oof_cfg_correct": cfg_ok},
        "idf": {"n_docs": len(items), "df": dict(sorted(idf_df.items()))},
        "label_distribution": {lab: r6(labels.count(lab) / len(labels)) for lab in LABELS},
    }
    with open(os.path.join(MODELS, "classifier.json"), "w", encoding="utf-8") as fh:
        json.dump(clf, fh, ensure_ascii=False, separators=(",", ":"))
    log("wrote models/classifier.json and models/templates.json in %.1fs" % (time.time() - t_start))

    templates, tpl_examples = mine_templates(pres, items, concepts, frames)
    eng_v = Engine(MODELS)
    eng_v.generic_nouns = gset
    templates = verify_templates(eng_v, templates)
    cooc, cooc_head = mine_cooc(items, pres, gset)
    related = mine_related(concepts)
    case_of = surface_case(items, concepts)
    def recase(table):
        return {k: [[case_of.get(o, o), n] for o, n in v] for k, v in table.items()}
    cooc, cooc_head, related = recase(cooc), recase(cooc_head), recase(related)
    aspects = mine_aspects(items)
    tpl_json = {
        "meta": {"created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "source": "data/train.jsonl + data/annotation_guidelines.md",
                 "generic_nouns": len(generic), "subjects": len(subjects),
                 "templates": {k: len(v) for k, v in templates.items()}},
        "generic_nouns": generic, "subjects": subjects, "templates": templates,
        "template_examples": {t["t"]: tpl_examples.get(t["t"]) for lab in LABELS for t in templates[lab] if t["source"] == "corpus"},
        "cooc": cooc, "cooc_head": cooc_head, "related": related, "aspects": aspects,
        "blueprints": BLUEPRINTS, "marks": MARKS,
    }
    with open(os.path.join(MODELS, "templates.json"), "w", encoding="utf-8") as fh:
        json.dump(tpl_json, fh, ensure_ascii=False, separators=(",", ":"))
    log("templates.json: generic nouns", len(generic), "| templates", {k: len(v) for k, v in templates.items()},
        "| aspects", len(aspects.get("_global", [])))

    # sanity: reload through the public engine and score the training set
    eng2 = Engine(MODELS)
    tr_acc = np.mean([eng2.analyze(it["text"], cache=True)["prediction"]["label"] == it["label"] for it in items])
    log(f"reloaded engine, training accuracy={tr_acc:.4f}")


if __name__ == "__main__":
    main()
