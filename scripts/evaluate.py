"""Evaluate Qrux on the held-out test set -> models/eval_report.json, models/corpus_stats.json,
docs/figures/*.png.

    python scripts/evaluate.py

Everything reported here is measured by this script; nothing is typed in by hand.
  * test metrics of the shipped model (accuracy, macro-F1, per-class P/R/F1, confusion)
  * challenge subset, by difficulty, by form, by subject
  * baselines: majority class, first-word keyword rules, TF-IDF + Naive Bayes,
    TF-IDF + logistic regression (bag of words), CFG frames only
  * feature-group ablation (cumulative and leave-one-out), learning curve
  * most informative features per class, every test error
"""
from __future__ import annotations

import collections
import json
import math
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from qrux_nlp.classifier import LABELS, build_vocab, fit_softmax, metrics, predict_matrix, to_matrix  # noqa: E402
from qrux_nlp.pipeline import Engine  # noqa: E402
from train_classifier import cue_lexicon, featurize, load  # noqa: E402
from qrux_nlp.features import FEATURE_GROUPS, lexicon_from_json  # noqa: E402

MODELS = os.path.join(ROOT, "models")
FIG = os.path.join(ROOT, "docs", "figures")
COLORS = {"definition": "#3A6EA5", "explanation": "#2E8B6E", "comparison": "#C0603A", "application": "#8A5FB0"}


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def r6(x):
    return float(round(float(x), 6))


def clean(m):
    out = {"accuracy": r6(m["accuracy"]), "macro_f1": r6(m["macro_f1"]), "n": m["n"], "confusion": m["confusion"],
           "per_class": {k: {kk: (r6(vv) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in m["per_class"].items()}}
    return out


def keyword_baseline(text):
    """First content word -> label (the 'just look at the first word' heuristic)."""
    w = text.strip().lower().split()
    first = w[0].strip("?.,:;()") if w else ""
    if first in ("define", "what", "state", "name", "list", "mention", "give"):
        return "definition"
    if first in ("explain", "why", "how", "describe", "discuss", "elaborate", "illustrate", "justify"):
        return "explanation"
    if first in ("compare", "differentiate", "distinguish", "contrast"):
        return "comparison"
    if first in ("calculate", "compute", "find", "solve", "determine", "design", "write", "draw", "apply", "use", "construct", "evaluate", "estimate", "prove", "show", "convert"):
        return "application"
    return "definition"


def subset_metrics(items, preds, key):
    groups = collections.defaultdict(lambda: ([], []))
    for it, p in zip(items, preds):
        k = it.get(key)
        if k is None:
            continue
        groups[k][0].append(it["label"])
        groups[k][1].append(p)
    return {k: {"accuracy": r6(np.mean([a == b for a, b in zip(g, pr)])), "n": len(g)} for k, (g, pr) in sorted(groups.items())}


def train_eval_groups(tr_pres, tr_y, te_pres, te_y, groups, C):
    lex_json = cue_lexicon(tr_pres, tr_y) if "cue" in groups else None
    lex = lexicon_from_json(lex_json) if lex_json else None
    F_tr = featurize(tr_pres, lex, groups)
    F_te = featurize(te_pres, lex, groups)
    vocab = build_vocab(F_tr, min_df=2)
    y = np.array([LABELS.index(l) for l in tr_y])
    W, b, _ = fit_softmax(to_matrix(F_tr, vocab), y, len(LABELS), C)
    P = predict_matrix(to_matrix(F_te, vocab), W, b)
    pred = [LABELS[k] for k in P.argmax(1)]
    return metrics(te_y, pred), len(vocab)


def main():
    t0 = time.time()
    os.makedirs(FIG, exist_ok=True)
    train, test = load("train"), load("test")
    eng = Engine(MODELS)
    C = eng.clf["meta"]["C"]
    log("test items:", len(test), "| C =", C)

    analyses = [eng.analyze(it["text"], cache=True) for it in test]
    pred = [a["prediction"]["label"] for a in analyses]
    gold = [it["label"] for it in test]
    m_test = metrics(gold, pred)
    log(f"TEST accuracy={m_test['accuracy']:.4f} macro-F1={m_test['macro_f1']:.4f}")
    errors = [{"id": it["id"], "text": it["text"], "gold": it["label"], "pred": p, "difficulty": it["difficulty"],
               "form": it["form"], "challenge": bool(it.get("challenge")),
               "probs": {k: r6(v) for k, v in a["prediction"]["probs"].items()}, "cfg": a["prediction"]["sources"]["cfg"]}
              for it, a, p in zip(test, analyses, pred) if p != it["label"]]
    ch = [(g, p) for it, g, p in zip(test, gold, pred) if it.get("challenge")]
    m_ch = metrics([g for g, _ in ch], [p for _, p in ch])
    log(f"challenge subset n={len(ch)} accuracy={m_ch['accuracy']:.4f}")

    # ambiguity calibration on test
    margins = [a["prediction"]["margin"] for a in analyses]
    amb = [a["prediction"]["ambiguous"] for a in analyses]
    ok = [p == g for p, g in zip(pred, gold)]
    calib = {"threshold": eng.margin_threshold,
             "flagged": int(sum(amb)), "flagged_accuracy": r6(np.mean([o for o, f in zip(ok, amb) if f])) if any(amb) else None,
             "confident": int(len(amb) - sum(amb)), "confident_accuracy": r6(np.mean([o for o, f in zip(ok, amb) if not f]))}
    log("calibration:", calib)

    # CFG-only on test
    cfg_lab = [a["cfg"]["category"] if a["cfg"]["matched"] else None for a in analyses]
    cov = sum(c is not None for c in cfg_lab)
    cfg_correct = sum(c == g for c, g in zip(cfg_lab, gold) if c is not None)
    majority = collections.Counter(it["label"] for it in train).most_common(1)[0][0]
    m_cfg_only = metrics(gold, [c if c else majority for c in cfg_lab])
    agree = [a["prediction"]["sources"]["agreement"] for a in analyses]
    cfg_stats = {"coverage": r6(cov / len(test)), "covered": cov, "precision": r6(cfg_correct / cov if cov else 0),
                 "accuracy_cfg_else_majority": r6(m_cfg_only["accuracy"]),
                 "ml_cfg_agreement": r6(np.mean([x for x in agree if x is not None])) if cov else None,
                 "rules": eng.cfg.grammar.visible_rules, "nonterminals": eng.cfg.grammar.visible_nonterminals}
    tr_cov = eng.grammar_coverage(train)
    cfg_stats["train_coverage"] = r6(tr_cov["coverage"])
    cfg_stats["train_precision"] = r6(tr_cov["precision"])
    log("CFG:", cfg_stats)

    # baselines
    base = {}
    base["majority class"] = clean(metrics(gold, [majority] * len(gold)))
    base["first-word keyword rules"] = clean(metrics(gold, [keyword_baseline(it["text"]) for it in test]))
    base["CFG frames only (else majority)"] = clean(m_cfg_only)
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.linear_model import LogisticRegression
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    Xtr = vec.fit_transform([it["text"] for it in train])
    Xte = vec.transform([it["text"] for it in test])
    ytr = [it["label"] for it in train]
    base["TF-IDF + Naive Bayes"] = clean(metrics(gold, list(MultinomialNB(alpha=0.1).fit(Xtr, ytr).predict(Xte))))
    base["TF-IDF + logistic regression"] = clean(metrics(gold, list(LogisticRegression(C=10, max_iter=5000).fit(Xtr, ytr).predict(Xte))))
    base["Qrux (full model)"] = clean(m_test)
    for k, v in base.items():
        log(f"  baseline {k:<34} acc={v['accuracy']:.4f} macroF1={v['macro_f1']:.4f}")

    # ablation (retrain per configuration with the shipped C)
    tr_pres = [eng.preprocess(it["text"], cache=True) for it in train]
    te_pres = [eng.preprocess(it["text"], cache=True) for it in test]
    ablation = []
    for k in range(1, len(FEATURE_GROUPS) + 1):
        g = FEATURE_GROUPS[:k]
        m, nf = train_eval_groups(tr_pres, ytr, te_pres, gold, g, C)
        ablation.append({"groups": g, "name": " + ".join(g), "accuracy": r6(m["accuracy"]), "macro_f1": r6(m["macro_f1"]), "features": nf})
        log(f"  ablation {'+'.join(g):<28} acc={m['accuracy']:.4f} f1={m['macro_f1']:.4f} ({nf} features)")
    loo = []
    for drop in FEATURE_GROUPS:
        g = [x for x in FEATURE_GROUPS if x != drop]
        m, nf = train_eval_groups(tr_pres, ytr, te_pres, gold, g, C)
        loo.append({"dropped": drop, "accuracy": r6(m["accuracy"]), "macro_f1": r6(m["macro_f1"]), "features": nf})
        log(f"  without {drop:<6} acc={m['accuracy']:.4f}")

    # learning curve
    rng = np.random.RandomState(42)
    by_lab = collections.defaultdict(list)
    for i, it in enumerate(train):
        by_lab[it["label"]].append(i)
    for v in by_lab.values():
        rng.shuffle(v)
    curve = []
    for frac in (0.1, 0.2, 0.3, 0.5, 0.7, 1.0):
        idx = sorted(i for v in by_lab.values() for i in v[: max(5, int(round(frac * len(v))))])
        m, _ = train_eval_groups([tr_pres[i] for i in idx], [ytr[i] for i in idx], te_pres, gold, FEATURE_GROUPS, C)
        curve.append({"fraction": frac, "n_train": len(idx), "accuracy": r6(m["accuracy"]), "macro_f1": r6(m["macro_f1"])})
        log(f"  learning curve {frac:.0%} n={len(idx)} acc={m['accuracy']:.4f}")

    # most informative features
    inv = {j: n for n, j in eng.clf["vocab"].items()}
    W = np.array(eng.clf["weights"])
    top = {}
    for c, lab in enumerate(LABELS):
        order = np.argsort(-W[c])[:15]
        top[lab] = [[inv[j], r6(W[c, j])] for j in order]

    # core NLP accuracy (copied from the core training report for one-stop display)
    core = json.load(open(os.path.join(MODELS, "core_report.json")))
    report = {
        "meta": {"created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "test_file": "data/test.jsonl", "n_test": len(test),
                 "n_train": len(train), "seconds": round(time.time() - t0, 1), "C": C},
        "test": clean(m_test),
        "challenge": clean(m_ch),
        "by_difficulty": subset_metrics(test, pred, "difficulty"),
        "by_form": subset_metrics(test, pred, "form"),
        "by_subject": subset_metrics(test, pred, "subject"),
        "calibration": calib,
        "cfg": cfg_stats,
        "baselines": base,
        "ablation": ablation,
        "leave_one_out": loo,
        "learning_curve": curve,
        "top_features": top,
        "errors": errors,
        "core": {"tagger_upos_acc_ewt": core["tagger"]["ewt_test"]["upos_acc"], "tagger_xpos_acc_ewt": core["tagger"]["ewt_test"]["xpos_acc"],
                 "parser_uas_ewt": core["parser"]["ewt_test_predicted_tags"]["uas"], "parser_las_ewt": core["parser"]["ewt_test_predicted_tags"]["las"],
                 "lemma_acc_ewt": core["lemmatizer"]["ewt_test_acc_gold_upos"],
                 "tokenizer_f1": (core.get("tokenizer") or {}).get("f1")},
    }
    json.dump(report, open(os.path.join(MODELS, "eval_report.json"), "w"), indent=1)
    corpus_stats(train, test, tr_pres)
    figures(report, train, test)
    log("done in %.1fs" % (time.time() - t0))


def corpus_stats(train, test, tr_pres):
    st = {"labels": LABELS}
    for name, items in (("train", train), ("test", test)):
        st[name] = {
            "n": len(items),
            "by_label": dict(collections.Counter(it["label"] for it in items)),
            "by_subject": dict(sorted(collections.Counter(it["subject"] for it in items).items(), key=lambda x: -x[1])),
            "by_form": dict(collections.Counter(it["form"] for it in items)),
            "by_difficulty": dict(collections.Counter(it["difficulty"] for it in items)),
            "challenge": sum(1 for it in items if it.get("challenge")),
            "words_mean": r6(np.mean([len(it["text"].split()) for it in items])),
        }
    wh = {lab: collections.Counter() for lab in LABELS}
    roots = {lab: collections.Counter() for lab in LABELS}
    pos = {lab: collections.Counter() for lab in LABELS}
    vocab = collections.Counter()
    lens = {lab: [] for lab in LABELS}
    for it, pre in zip(train, tr_pres):
        lab = it["label"]
        toks = pre["tokens"]
        lens[lab].append(len(toks))
        for t in toks:
            pos[lab][t["upos"]] += 1
            if t["upos"] != "PUNCT":
                vocab[t["lemma"].lower()] += 1
            if t["xpos"] in ("WP", "WDT", "WRB", "WP$"):
                wh[lab][t["text"].lower()] += 1
        r = pre["root"]
        if r >= 0:
            roots[lab][toks[r]["lemma"].lower()] += 1
    st["per_label"] = {lab: {"top_wh": wh[lab].most_common(8), "top_root_lemmas": roots[lab].most_common(12),
                             "pos_distribution": {k: r6(v / sum(pos[lab].values())) for k, v in pos[lab].most_common()},
                             "tokens_mean": r6(np.mean(lens[lab]))} for lab in LABELS}
    st["vocabulary_size"] = len(vocab)
    st["zipf"] = [[i + 1, c] for i, (_, c) in enumerate(vocab.most_common(300))]
    st["top_lemmas"] = vocab.most_common(40)
    json.dump(st, open(os.path.join(MODELS, "corpus_stats.json"), "w"), indent=1)


def figures(rep, train, test):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "axes.titlesize": 11, "figure.dpi": 200, "savefig.bbox": "tight"})

    # class distribution
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    x = np.arange(len(LABELS))
    tr = [sum(1 for it in train if it["label"] == l) for l in LABELS]
    te = [sum(1 for it in test if it["label"] == l) for l in LABELS]
    ax.bar(x - 0.2, tr, 0.4, color=[COLORS[l] for l in LABELS], label="train")
    ax.bar(x + 0.2, te, 0.4, color=[COLORS[l] for l in LABELS], alpha=0.45, label="test (held out)")
    for i in range(len(LABELS)):
        ax.text(x[i] - 0.2, tr[i] + 5, str(tr[i]), ha="center", fontsize=8)
        ax.text(x[i] + 0.2, te[i] + 5, str(te[i]), ha="center", fontsize=8)
    ax.set_xticks(x, [l.capitalize() for l in LABELS]); ax.set_ylabel("questions"); ax.legend(frameon=False)
    ax.set_title("Dataset: questions per category")
    fig.savefig(os.path.join(FIG, "class_distribution.png")); plt.close(fig)

    # confusion matrix
    cm = np.array(rep["test"]["confusion"])
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(cm, cmap="Blues")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "#222", fontsize=11, fontweight="bold")
    ax.set_xticks(range(4), [l[:5].capitalize() + "." for l in LABELS]); ax.set_yticks(range(4), [l.capitalize() for l in LABELS])
    ax.set_xlabel("predicted"); ax.set_ylabel("gold")
    ax.set_title(f"Confusion matrix (test, n={rep['test']['n']})")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.savefig(os.path.join(FIG, "confusion_matrix.png")); plt.close(fig)

    # per-class P/R/F1
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    for k, (met, a) in enumerate((("precision", 1.0), ("recall", 0.7), ("f1", 0.4))):
        vals = [rep["test"]["per_class"][l][met] for l in LABELS]
        ax.bar(x + (k - 1) * 0.26, vals, 0.26, color=[COLORS[l] for l in LABELS], alpha=a, label=met.upper() if met == "f1" else met.capitalize())
    ax.set_ylim(min(0.6, min(rep["test"]["per_class"][l]["f1"] for l in LABELS) - 0.05), 1.0)
    ax.set_xticks(x, [l.capitalize() for l in LABELS]); ax.legend(frameon=False, ncol=3, loc="lower right"); ax.set_title("Per-class precision, recall and F1 (test)")
    fig.savefig(os.path.join(FIG, "per_class_f1.png")); plt.close(fig)

    # baselines
    names = list(rep["baselines"].keys())
    accs = [rep["baselines"][n]["accuracy"] for n in names]
    f1s = [rep["baselines"][n]["macro_f1"] for n in names]
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    y = np.arange(len(names))
    ax.barh(y + 0.18, accs, 0.36, color="#3A6EA5", label="accuracy")
    ax.barh(y - 0.18, f1s, 0.36, color="#9DB7D5", label="macro-F1")
    for i, v in enumerate(accs):
        ax.text(v + 0.01, i + 0.18, f"{v:.3f}", va="center", fontsize=8)
    ax.set_yticks(y, names); ax.set_xlim(0, 1.1); ax.invert_yaxis()
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    ax.set_title("Baselines vs Qrux (held-out test set)")
    fig.savefig(os.path.join(FIG, "baselines.png")); plt.close(fig)

    # ablation
    ab = rep["ablation"]
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    names = ["+" + a["groups"][-1] if i else a["groups"][0] for i, a in enumerate(ab)]
    ax.plot(range(len(ab)), [a["accuracy"] for a in ab], "o-", color="#3A6EA5", label="accuracy")
    ax.plot(range(len(ab)), [a["macro_f1"] for a in ab], "s--", color="#C0603A", label="macro-F1")
    for i, a in enumerate(ab):
        ax.text(i, a["accuracy"] + 0.004, f"{a['accuracy']:.3f}", ha="center", fontsize=8)
    lo = min(min(a["accuracy"], a["macro_f1"]) for a in ab)
    hi = max(max(a["accuracy"], a["macro_f1"]) for a in ab)
    ax.set_ylim(lo - 0.01, hi + 0.012)
    ax.set_xticks(range(len(ab)), names); ax.legend(frameon=False, loc="lower right"); ax.set_ylabel("score")
    ax.set_title("Cumulative feature-group ablation (test)")
    fig.savefig(os.path.join(FIG, "ablation.png")); plt.close(fig)

    # learning curve
    lc = rep["learning_curve"]
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    ax.plot([c["n_train"] for c in lc], [c["accuracy"] for c in lc], "o-", color="#2E8B6E")
    for c in lc:
        ax.text(c["n_train"], c["accuracy"] + 0.004, f"{c['accuracy']:.3f}", ha="center", fontsize=8)
    ax.set_xlabel("training questions"); ax.set_ylabel("test accuracy"); ax.set_title("Learning curve")
    fig.savefig(os.path.join(FIG, "learning_curve.png")); plt.close(fig)

    # core NLP accuracy
    core = rep["core"]
    items = [("Lemmatizer", core["lemma_acc_ewt"]), ("POS tagger (UPOS)", core["tagger_upos_acc_ewt"]),
             ("POS tagger (XPOS)", core["tagger_xpos_acc_ewt"]), ("Parser UAS", core["parser_uas_ewt"]), ("Parser LAS", core["parser_las_ewt"])]
    if core.get("tokenizer_f1"):
        items.insert(0, ("Tokenizer F1", core["tokenizer_f1"]))
    fig, ax = plt.subplots(figsize=(6.0, 2.8))
    ax.barh(range(len(items)), [v for _, v in items], color="#5B6B7F")
    for i, (_, v) in enumerate(items):
        ax.text(v + 0.005, i, f"{100 * v:.1f}%", va="center", fontsize=8)
    ax.set_yticks(range(len(items)), [n for n, _ in items]); ax.set_xlim(0.5, 1.05); ax.invert_yaxis()
    ax.set_title("Core NLP components on UD English-EWT test")
    fig.savefig(os.path.join(FIG, "core_accuracy.png")); plt.close(fig)


if __name__ == "__main__":
    main()
