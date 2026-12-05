"""Train the averaged-perceptron POS tagger on UD EWT+GUM train; export models/tagger.json.

    python scripts/train_tagger.py --mode joint --epochs 10            # train + export
    python scripts/train_tagger.py --mode upos --epochs 5 --no-export  # experiment
    python scripts/train_tagger.py --jackknife 4 --epochs 6            # predicted tags
                                                                       # for parser training

Algorithm (Collins 2002; Honnibal 2013 "A good POS tagger in 200 lines"):
  for each epoch (sentences shuffled with a fixed seed):
    for each word, left to right:
      if the word is in the tag dictionary: take that tag (no training)
      else: features -> scores -> guess = argmax;  if guess != gold:
            w[f][gold] += 1 ; w[f][guess] -= 1   for every active feature f
      the *guessed* tag becomes the previous-tag feature for the next word
  the final weights are the average of the weights after every example.
Model selection: best epoch on dev; pruning threshold: highest dev accuracy within the
8 MB budget.  Official numbers come from re-loading the exported JSON.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core_common import MODELS_DIR, UD_DIR, dump_json, load_bank, load_split, log, now_iso, update_report  # noqa: E402
from perceptron import AveragedPerceptron, export_sparse  # noqa: E402

from qrux_nlp.tagger import START, START2, Tagger, sentence_context, tag_features  # noqa: E402

SEED = 13
SIZE_BUDGET = 8 * 1000 * 1000


def class_of(w, mode):
    if mode == "joint":
        return w["upos"] + "|" + w["xpos"]
    if mode == "upos":
        return w["upos"]
    return w["xpos"]


def make_tagdict(sents, mode, freq_thresh=20, ambiguity_thresh=0.97):
    counts = collections.defaultdict(collections.Counter)
    for s in sents:
        for w in s.words:
            counts[w["form"]][class_of(w, mode)] += 1
    td = {}
    for word, c in counts.items():
        tag, mode_n = sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        n = sum(c.values())
        if n >= freq_thresh and mode_n / n >= ambiguity_thresh:
            td[word] = tag
    return td


def build_vocab(sents, mode, tagdict, min_count):
    cnt = collections.Counter()
    for s in sents:
        words = s.forms
        lows, shapes = sentence_context(words)
        p1, p2 = START, START2
        for i, w in enumerate(s.words):
            if words[i] not in tagdict:
                cnt.update(tag_features(i, words, lows, shapes, p1, p2))
            p2, p1 = p1, class_of(w, mode)
    feats = sorted(f for f, c in cnt.items() if c >= min_count)
    return {f: i for i, f in enumerate(feats)}, len(cnt)


def tag_np(A, vocab, classes, class_idx, tagdict, words):
    lows, shapes = sentence_context(words)
    p1, p2 = START, START2
    out = []
    get = vocab.get
    for i, w in enumerate(words):
        t = tagdict.get(w)
        if t is None:
            rows = [j for j in (get(f) for f in tag_features(i, words, lows, shapes, p1, p2)) if j is not None]
            t = classes[int(np.argmax(A[rows].sum(axis=0)))] if rows else classes[0]
        out.append(t)
        p2, p1 = p1, t
    return out


def accuracy(A, vocab, classes, class_idx, tagdict, sents, mode):
    ok = tot = 0
    for s in sents:
        pred = tag_np(A, vocab, classes, class_idx, tagdict, s.forms)
        for p, w in zip(pred, s.words):
            ok += p == class_of(w, mode)
            tot += 1
    return ok / tot


def train(train_sents, dev_sents, mode, epochs, min_count, log_prefix="", eval_dev=True):
    tagdict = make_tagdict(train_sents, mode)
    classes = sorted({class_of(w, mode) for s in train_sents for w in s.words})
    class_idx = {c: i for i, c in enumerate(classes)}
    vocab, n_all = build_vocab(train_sents, mode, tagdict, min_count)
    log(log_prefix, f"classes={len(classes)} tagdict={len(tagdict)} features={len(vocab)} (all={n_all})")
    model = AveragedPerceptron(vocab, len(classes))
    rng = random.Random(SEED)
    order = list(range(len(train_sents)))
    best = (-1.0, 0, None)
    history = []
    for ep in range(1, epochs + 1):
        t0 = time.time()
        rng.shuffle(order)
        correct = total = 0
        for si in order:
            s = train_sents[si]
            words = s.forms
            lows, shapes = sentence_context(words)
            p1, p2 = START, START2
            for i, w in enumerate(s.words):
                gold = class_of(w, mode)
                t = tagdict.get(words[i])
                if t is None:
                    rows = model.rows(tag_features(i, words, lows, shapes, p1, p2))
                    g = class_idx[gold]
                    pi = int(np.argmax(model.scores(rows))) if rows else 0
                    model.update(rows, g, pi)
                    model.tick()
                    t = classes[pi]
                correct += t == gold
                total += 1
                p2, p1 = p1, t
        msg = f"epoch {ep} train_acc={correct / total:.4f} time={time.time() - t0:.1f}s"
        if eval_dev:
            A = model.averaged()
            dacc = accuracy(A, vocab, classes, class_idx, tagdict, dev_sents, mode)
            msg += f" dev_acc={dacc:.4f}"
            history.append({"epoch": ep, "train_acc": round(correct / total, 6), "dev_acc": round(dacc, 6)})
            if dacc > best[0]:
                best = (dacc, ep, A)
            else:
                del A
        log(log_prefix, msg)
    if not eval_dev:
        best = (None, epochs, model.averaged())
    return {
        "tagdict": tagdict, "classes": classes, "class_idx": class_idx, "vocab": vocab,
        "avg": best[2], "best_epoch": best[1], "best_dev": best[0], "history": history,
        "n_features_all": n_all,
    }


def export(res, threshold, train_n, epochs_run, mode, path):
    inv = [None] * len(res["vocab"])
    for f, i in res["vocab"].items():
        inv[i] = f
    weights, kept = export_sparse(res["avg"], inv, threshold)
    classes = res["classes"]
    cidx = res["class_idx"]
    model = {
        "meta": {
            "model": "greedy averaged perceptron POS tagger (joint UPOS|XPOS classes)",
            "training_data": "UD_English-EWT train + UD_English-GUM train",
            "training_sentences": train_n,
            "epochs_run": epochs_run,
            "best_epoch": res["best_epoch"],
            "features_before_pruning": len(res["vocab"]),
            "features_after_pruning": len(weights),
            "weights_before_pruning": int(np.count_nonzero(res["avg"])),
            "weights_after_pruning": kept,
            "prune_threshold": threshold,
            "created": now_iso(),
        },
        "classes": classes,
        "tagdict": {w: cidx[t] for w, t in sorted(res["tagdict"].items())},
        "weights": weights,
    }
    size = dump_json(model, path)
    return model, size


def eval_tagger_json(tagger, sents):
    ok_u = ok_x = ok_j = tot = 0
    for s in sents:
        pred = tagger.tag(s.forms)
        for (u, x), w in zip(pred, s.words):
            ok_u += u == w["upos"]
            ok_x += x == w["xpos"]
            ok_j += (u == w["upos"] and x == w["xpos"])
            tot += 1
    return {"upos_acc": round(ok_u / tot, 6), "xpos_acc": round(ok_x / tot, 6), "joint_acc": round(ok_j / tot, 6), "tokens": tot}


def jackknife(train_sents, k, epochs, min_count):
    """Predicted UPOS/XPOS for every training sentence from a tagger that never saw it."""
    out = [None] * len(train_sents)
    for fold in range(k):
        held = [i for i in range(len(train_sents)) if i % k == fold]
        rest = [train_sents[i] for i in range(len(train_sents)) if i % k != fold]
        res = train(rest, None, "joint", epochs, min_count, log_prefix=f"[fold {fold}]", eval_dev=False)
        ok = tot = 0
        for i in held:
            s = train_sents[i]
            pred = tag_np(res["avg"], res["vocab"], res["classes"], res["class_idx"], res["tagdict"], s.forms)
            out[i] = pred
            for p, w in zip(pred, s.words):
                ok += p == class_of(w, "joint")
                tot += 1
        log(f"[fold {fold}] held-out joint acc {ok / tot:.4f}")
        del res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="joint", choices=["joint", "upos", "xpos"])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--min-count", type=int, default=2)
    ap.add_argument("--no-export", action="store_true")
    ap.add_argument("--jackknife", type=int, default=0)
    args = ap.parse_args()

    train_sents = load_split("train")
    dev_sents = load_split("dev")
    log("train sentences", len(train_sents), "dev", len(dev_sents))

    if args.jackknife:
        preds = jackknife(train_sents, args.jackknife, args.epochs, args.min_count)
        path = os.path.join(UD_DIR, "train_jackknife_tags.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"k": args.jackknife, "epochs": args.epochs, "tags": preds}, fh)
        ok = tot = 0
        for s, p in zip(train_sents, preds):
            for t, w in zip(p, s.words):
                ok += t == class_of(w, "joint")
                tot += 1
        log("jackknife overall joint acc", round(ok / tot, 4))
        update_report("jackknife", {"folds": args.jackknife, "epochs": args.epochs, "joint_acc_on_train": round(ok / tot, 6)})
        return

    t0 = time.time()
    res = train(train_sents, dev_sents, args.mode, args.epochs, args.min_count, log_prefix=f"[{args.mode}]")
    train_time = time.time() - t0
    log(f"[{args.mode}] best epoch {res['best_epoch']} dev {res['best_dev']:.4f} train_time={train_time:.0f}s")
    if args.mode != "joint":
        # experiment only: record per-level dev accuracy for the joint-vs-separate comparison
        update_report(f"tagger_experiment_{args.mode}", {"best_epoch": res["best_epoch"], "dev_acc": round(res["best_dev"], 6), "history": res["history"]})
        return
    # dev accuracy (per level) of the unpruned joint model, for the comparison
    if args.no_export:
        return

    # choose pruning threshold: best dev accuracy with file size within budget
    path = os.path.join(MODELS_DIR, "tagger.json")
    tried = []
    best = None
    for thr in (0.5, 0.6, 0.75, 1.0, 1.5, 2.0):
        model, size = export(res, thr, len(train_sents), args.epochs, args.mode, path)
        tg = Tagger(model)
        dev = eval_tagger_json(tg, dev_sents)
        tried.append({"threshold": thr, "bytes": size, **dev})
        log(f"threshold={thr} size={size / 1e6:.2f}MB dev={dev}")
        if size <= SIZE_BUDGET and (best is None or dev["joint_acc"] > best[1] + 1e-9):
            best = (thr, dev["joint_acc"])
    thr = best[0]
    model, size = export(res, thr, len(train_sents), args.epochs, args.mode, path)
    tagger = Tagger.load(path)  # official: re-load the exported, rounded JSON
    report = {
        "mode": "joint UPOS|XPOS",
        "training_sentences": len(train_sents),
        "epochs_run": args.epochs,
        "best_epoch": res["best_epoch"],
        "history": res["history"],
        "classes": len(res["classes"]),
        "tagdict_entries": len(res["tagdict"]),
        "features_seen": res["n_features_all"],
        "features_before_pruning": len(res["vocab"]),
        "features_after_pruning": model["meta"]["features_after_pruning"],
        "weights_before_pruning": model["meta"]["weights_before_pruning"],
        "weights_after_pruning": model["meta"]["weights_after_pruning"],
        "prune_threshold": thr,
        "pruning_search": tried,
        "file_bytes": size,
        "train_seconds": round(train_time, 1),
        "dev": eval_tagger_json(tagger, dev_sents),
        "ewt_test": eval_tagger_json(tagger, load_bank("ewt", "test")),
        "gum_test": eval_tagger_json(tagger, load_bank("gum", "test")),
    }
    model["meta"]["accuracy"] = {"ewt_test": report["ewt_test"], "gum_test": report["gum_test"], "dev": report["dev"]}
    size = dump_json(model, path)
    report["file_bytes"] = size
    log("final", json.dumps({k: report[k] for k in ("dev", "ewt_test", "gum_test", "file_bytes")}))
    update_report("tagger", report)


if __name__ == "__main__":
    main()
