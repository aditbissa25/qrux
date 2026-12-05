"""Train the labeled arc-hybrid dependency parser; export models/depparse.json.

    python scripts/train_parser.py --epochs 10

Training = averaged perceptron + dynamic oracle with error exploration
(Goldberg & Nivre 2012/2013):

  for every configuration c reached while parsing a training sentence:
      pred  = highest-scoring valid transition
      cost(t) = number of gold arcs that become unreachable if t is applied
                (arc-hybrid costs, computed in O(#dependents), see ``costs`` below)
      gold  = highest-scoring transition among those with minimal cost
      if cost(pred) > min cost:  w[f][gold] += 1, w[f][pred] -= 1 for all features f
      follow pred if it is optimal, or (after the first epoch) with probability
      p_explore even if it is wrong - so the model learns to recover from its own
      mistakes - otherwise follow gold.

Non-projective training trees are projectivised by *lifting* (Nivre & Nilsson 2005,
without label encoding): repeatedly re-attach the dependent of the shortest
non-projective arc to its grandparent.  Training uses jack-knifed predicted POS tags
(scripts/train_tagger.py --jackknife 4) so the parser sees realistic tagging errors.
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

from qrux_nlp.depparse import (LEFT, RIGHT, ROOT_LABEL, ROOT_TOKEN, SHIFT, TEMPLATES, DepParser,  # noqa: E402
                               State, make_classes, parse_class, parser_features)
from qrux_nlp.tagger import Tagger  # noqa: E402

SEED = 7
SIZE_BUDGET = 14 * 1000 * 1000


# ----------------------------------------------------------------------------- trees
def gold_heads_root_n(heads, n):
    """0-based heads with -1 root -> heads where ROOT is token n."""
    return [n if h < 0 else h for h in heads]


def is_projective_arc(d, heads, n):
    h = heads[d]
    lo, hi = (d, h) if d < h else (h, d)
    for k in range(lo + 1, hi):
        x = k
        while x != h and x != n:
            x = heads[x]
        if x != h:
            return False
    return True


def projectivize(heads):
    """Lift non-projective arcs (heads use ROOT = n). Returns (new_heads, n_lifts)."""
    n = len(heads)
    heads = list(heads)
    lifts = 0
    while True:
        bad = [d for d in range(n) if heads[d] != n and not is_projective_arc(d, heads, n)]
        if not bad:
            return heads, lifts
        d = min(bad, key=lambda x: (abs(x - heads[x]), x))
        heads[d] = heads[heads[d]]
        lifts += 1


# ----------------------------------------------------------------------------- oracle
def costs(st, gh, gdeps, on_stack):
    """Unlabeled arc-hybrid transition costs (None = transition not allowed).

    SHIFT  loses: b's gold head if it is on the stack below s0; b's gold dependents
           that are on the stack; and, if b is the gold root word, the root arc when
           the stack is not empty (single-root constraint: the root word must end up
           alone on the stack, so nothing may lie below it).
    LEFT   loses: s0's gold head if it is s1 or in the buffer after b; s0's gold
           dependents still in the buffer.
    RIGHT  loses: s0's gold head if it is in the buffer; s0's gold dependents in the
           buffer.
    For the gold root word r on the stack, its root arc is only still reachable if r is
    the bottom stack element, so LEFT/RIGHT on s0 = r cost the root arc only then.
    (Verified exhaustively against brute-force search by scripts/check_oracle.py.)
    """
    stack = st.stack
    k = len(stack)
    b = st.b
    n = st.n
    s0 = stack[-1] if k else -1
    s1 = stack[-2] if k > 1 else -1
    c_sh = c_l = c_r = None
    if b < n:
        c = 0
        hb = gh[b]
        if hb < b and on_stack[hb] and hb != s0:
            c += 1
        elif hb == n and k > 0:
            c += 1
        for d in gdeps[b]:
            if d < b and on_stack[d]:
                c += 1
        c_sh = c
    if k:
        dep_in_buf = 0
        for d in gdeps[s0]:
            if d >= b:
                dep_in_buf += 1
        h = gh[s0]
        if b < n or k == 1:
            if h == n:
                lost_head = 1 if (b < n and k == 1) else 0
            else:
                lost_head = 1 if (h != b and (h == s1 or h > b)) else 0
            c_l = dep_in_buf + lost_head
        if k > 1:
            if h == n:
                lost_head = 0  # root word not at the stack bottom: root arc already lost
            else:
                lost_head = 1 if h >= b else 0
            c_r = dep_in_buf + lost_head
    return c_sh, c_l, c_r


# ----------------------------------------------------------------------------- data
def prepare(sents, tag_seqs, project=True):
    data = []
    nonproj = lifts = 0
    for s, tags in zip(sents, tag_seqs):
        n = len(s.words)
        gh = gold_heads_root_n(s.heads, n)
        if project:
            gh2, nl = projectivize(gh)
            if nl:
                nonproj += 1
                lifts += nl
            gh = gh2
        gl = s.deprels
        gdeps = [[] for _ in range(n + 1)]
        for d, h in enumerate(gh):
            gdeps[h].append(d)
        W = [w.lower() for w in s.forms] + [ROOT_TOKEN]
        P = list(tags) + [ROOT_TOKEN]
        data.append((n, W, P, gh, gl, gdeps))
    return data, nonproj, lifts


class Trainer:
    def __init__(self, classes, vocab):
        self.classes = classes
        self.C = len(classes)
        self.model = AveragedPerceptron(vocab, self.C)
        self.L_of = {}
        self.R_of = {}
        for i, c in enumerate(classes):
            m, l = parse_class(c)
            if m == LEFT:
                self.L_of[l] = i
            elif m == RIGHT:
                self.R_of[l] = i
        self.root_idx = self.L_of[ROOT_LABEL]
        self.left_nonroot = np.array([i for l, i in sorted(self.L_of.items()) if l != ROOT_LABEL], dtype=np.int64)
        self.right_all = np.array([i for l, i in sorted(self.R_of.items()) if l != ROOT_LABEL], dtype=np.int64)
        self.valid_cache = {}

    def valid_idx(self, can_shift, can_left, can_right, at_root):
        key = (can_shift, can_left, can_right, at_root)
        v = self.valid_cache.get(key)
        if v is None:
            parts = []
            if can_shift:
                parts.append(np.array([0], dtype=np.int64))
            if can_left:
                parts.append(np.array([self.root_idx], dtype=np.int64) if at_root else self.left_nonroot)
            if can_right:
                parts.append(self.right_all)
            v = np.sort(np.concatenate(parts))
            self.valid_cache[key] = v
        return v

    def cost_of(self, c, st, gh, gl, base):
        c_sh, c_l, c_r = base
        if c == 0:
            return c_sh
        m, l = parse_class(self.classes[c])
        s0 = st.stack[-1]
        if m == LEFT:
            return c_l + (1 if gh[s0] == st.b and gl[s0] != l and not (st.b == st.n) else 0)
        s1 = st.stack[-2]
        return c_r + (1 if gh[s0] == s1 and gl[s0] != l else 0)

    def best_gold(self, scores, st, gh, gl, base, at_root):
        """Highest-scoring transition among those of minimal cost."""
        c_sh, c_l, c_r = base
        cands = []  # (cost, index array)
        s0 = st.stack[-1] if st.stack else -1
        if c_sh is not None:
            cands.append((c_sh, np.array([0], dtype=np.int64)))
        if c_l is not None:
            if at_root:
                cands.append((c_l, np.array([self.root_idx], dtype=np.int64)))
            elif gh[s0] == st.b:
                gi = self.L_of.get(gl[s0])
                if gi is not None and gi != self.root_idx:
                    cands.append((c_l, np.array([gi], dtype=np.int64)))
                cands.append((c_l + 1, self.left_nonroot))
            else:
                cands.append((c_l, self.left_nonroot))
        if c_r is not None:
            if gh[s0] == st.stack[-2]:
                gi = self.R_of.get(gl[s0])
                if gi is not None:
                    cands.append((c_r, np.array([gi], dtype=np.int64)))
                cands.append((c_r + 1, self.right_all))
            else:
                cands.append((c_r, self.right_all))
        mc = min(c for c, _ in cands)
        best = -1
        bs = None
        for c, idx in cands:
            if c != mc:
                continue
            j = idx[int(np.argmax(scores[idx]))]
            if bs is None or scores[j] > bs or (scores[j] == bs and j < best):
                best, bs = int(j), scores[j]
        return best, mc

    def train_sentence(self, item, explore, rng, p_explore):
        n, W, P, gh, gl, gdeps = item
        st = State(n)
        on_stack = [False] * (n + 1)
        model = self.model
        classes = self.classes
        errors = 0
        while not st.terminal():
            vm = st.valid_moves()
            valid = self.valid_idx(*vm)
            rows = model.rows(parser_features(st, W, P))
            scores = model.scores(rows)
            pred = int(valid[int(np.argmax(scores[valid]))])
            base = costs(st, gh, gdeps, on_stack)
            gold, mc = self.best_gold(scores, st, gh, gl, base, vm[3])
            pc = self.cost_of(pred, st, gh, gl, base)
            if pc > mc:
                model.update(rows, gold, pred)
                errors += 1
                follow = pred if (explore and rng.random() < p_explore) else gold
            else:
                follow = pred
            model.tick()
            m, l = parse_class(classes[follow])
            if m == SHIFT:
                on_stack[st.b] = True
            else:
                on_stack[st.stack[-1]] = False
            st.apply(m, l)
        return errors

    def oracle_features(self, item, counter):
        """Follow the (static) optimal path and count features (vocabulary building)."""
        n, W, P, gh, gl, gdeps = item
        st = State(n)
        on_stack = [False] * (n + 1)
        while not st.terminal():
            vm = st.valid_moves()
            counter.update(parser_features(st, W, P))
            base = costs(st, gh, gdeps, on_stack)
            zeros = np.zeros(self.C, dtype=np.float32)
            gold, _ = self.best_gold(zeros, st, gh, gl, base, vm[3])
            m, l = parse_class(self.classes[gold])
            if m == SHIFT:
                on_stack[st.b] = True
            else:
                on_stack[st.stack[-1]] = False
            st.apply(m, l)
            if m != SHIFT:
                pass
        return st


def parse_np(A, vocab, classes, moves, mlabels, W, P):
    n = len(W) - 1
    st = State(n)
    get = vocab.get
    nc = len(classes)
    while not st.terminal():
        can_shift, can_left, can_right, at_root = st.valid_moves()
        rows = [j for j in (get(f) for f in parser_features(st, W, P)) if j is not None]
        scores = A[rows].sum(axis=0) if rows else np.zeros(nc)
        best, bs = -1, None
        for c in np.argsort(-scores, kind="stable"):
            m = moves[c]
            if m == SHIFT:
                ok = can_shift
            elif m == LEFT:
                ok = can_left and ((mlabels[c] == ROOT_LABEL) == at_root)
            else:
                ok = can_right and mlabels[c] != ROOT_LABEL
            if ok:
                best = int(c)
                break
        st.apply(moves[best], mlabels[best])
    return [(-1 if h == n else h) for h in st.heads], st.labels


def attachment(pred_heads, pred_labels, sents, punct=True):
    uas = las = tot = 0
    for (ph, pl), s in zip(zip(pred_heads, pred_labels), sents):
        for i, w in enumerate(s.words):
            if not punct and w["upos"] == "PUNCT":
                continue
            tot += 1
            if ph[i] == w["head"]:
                uas += 1
                if pl[i] == w["deprel"]:
                    las += 1
    return uas / tot, las / tot


def eval_np(A, vocab, classes, sents, tags):
    moves, mlabels = zip(*[parse_class(c) for c in classes])
    H, L = [], []
    for s, t in zip(sents, tags):
        W = [w.lower() for w in s.forms] + [ROOT_TOKEN]
        P = list(t) + [ROOT_TOKEN]
        h, l = parse_np(A, vocab, classes, moves, mlabels, W, P)
        H.append(h)
        L.append(l)
    return attachment(H, L, sents)


def eval_json(parser, sents, tags):
    H, L = [], []
    for s, t in zip(sents, tags):
        out = parser.parse(s.forms, None, t)
        H.append([h for h, _ in out])
        L.append([l for _, l in out])
    uas, las = attachment(H, L, sents)
    uas_np, las_np = attachment(H, L, sents, punct=False)
    return {"uas": round(uas, 6), "las": round(las, 6), "uas_no_punct": round(uas_np, 6),
            "las_no_punct": round(las_np, 6), "sentences": len(sents)}


def tag_with(tagger, sents):
    return [[x for _, x in tagger.tag(s.forms)] for s in sents]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--min-count", type=int, default=4)
    ap.add_argument("--p-explore", type=float, default=0.9)
    ap.add_argument("--gold-tags", action="store_true", help="train on gold tags instead of jack-knifed")
    ap.add_argument("--limit", type=int, default=0, help="debug: use only N training sentences")
    ap.add_argument("--vocab-only", action="store_true")
    args = ap.parse_args()

    train_sents = load_split("train")
    dev_sents = load_split("dev")
    jk_path = os.path.join(UD_DIR, "train_jackknife_tags.json")
    if not args.gold_tags and os.path.exists(jk_path):
        with open(jk_path, encoding="utf-8") as fh:
            jk = json.load(fh)["tags"]
        train_tags = [[t.split("|")[1] for t in seq] for seq in jk]
        tag_source = "jackknifed (4-fold) predicted XPOS"
    else:
        train_tags = [s.xpos for s in train_sents]
        tag_source = "gold XPOS"
    if args.limit:
        train_sents = train_sents[: args.limit]
        train_tags = train_tags[: args.limit]
    log("train", len(train_sents), "tags:", tag_source)
    tagger = Tagger.load(os.path.join(MODELS_DIR, "tagger.json"))
    dev_tags = tag_with(tagger, dev_sents)

    data, nonproj, lifts = prepare(train_sents, train_tags)
    log(f"non-projective training trees: {nonproj} ({lifts} lifts)")
    left_labels, right_labels = set(), set()
    for n, W, P, gh, gl, gdeps in data:
        for d in range(n):
            (left_labels if gh[d] > d else right_labels).add(gl[d])
    right_labels.discard(ROOT_LABEL)
    classes = make_classes(left_labels, right_labels)
    log("classes", len(classes))

    # vocabulary from the static-oracle path
    tmp = Trainer(classes, {})
    cnt = collections.Counter()
    for item in data:
        tmp.oracle_features(item, cnt)
    vocab_list = sorted(f for f, c in cnt.items() if c >= args.min_count)
    vocab = {f: i for i, f in enumerate(vocab_list)}
    log(f"features seen={len(cnt)} kept(min_count={args.min_count})={len(vocab)} "
        f"matrix={len(vocab) * len(classes) * 12 / 1e9:.2f} GB")
    n_seen = len(cnt)
    del cnt, tmp
    if args.vocab_only:
        return

    tr = Trainer(classes, vocab)
    rng = random.Random(SEED)
    order = list(range(len(data)))
    best = (-1.0, 0, None)
    history = []
    t_start = time.time()
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        rng.shuffle(order)
        errs = 0
        for si in order:
            errs += tr.train_sentence(data[si], ep > 1, rng, args.p_explore)
        A = tr.model.averaged()
        uas, las = eval_np(A, vocab, classes, dev_sents, dev_tags)
        history.append({"epoch": ep, "errors": errs, "dev_uas": round(uas, 6), "dev_las": round(las, 6)})
        log(f"epoch {ep} errors={errs} dev UAS={uas:.4f} LAS={las:.4f} ({time.time() - t0:.0f}s)")
        if las > best[0]:
            best = (las, ep, A)
        else:
            del A
    train_time = time.time() - t_start
    avg = best[2]
    log(f"best epoch {best[1]} dev LAS {best[0]:.4f}")
    del tr

    inv = vocab_list
    path = os.path.join(MODELS_DIR, "depparse.json")
    tried = []
    chosen = None
    for thr in (0.5, 1.0, 2.0, 3.0, 5.0, 8.0):
        weights, kept = export_sparse(avg, inv, thr)
        model = {"meta": {}, "templates": TEMPLATES, "classes": classes, "weights": weights}
        size = dump_json(model, path)
        dev = eval_json(DepParser(model), dev_sents, dev_tags)
        tried.append({"threshold": thr, "bytes": size, "features": len(weights), "weights": kept, **dev})
        log(f"threshold={thr} size={size / 1e6:.2f}MB features={len(weights)} weights={kept} dev={dev}")
        if size <= SIZE_BUDGET and (chosen is None or dev["las"] > chosen[1] + 1e-9):
            chosen = (thr, dev["las"])
        if size < SIZE_BUDGET * 0.5:
            break
    thr = chosen[0]
    weights, kept = export_sparse(avg, inv, thr)
    meta = {
        "model": "arc-hybrid labeled transition parser, averaged perceptron, dynamic oracle",
        "training_data": "UD_English-EWT train + UD_English-GUM train (non-projective trees lifted)",
        "training_sentences": len(train_sents),
        "training_tags": tag_source,
        "epochs_run": args.epochs,
        "best_epoch": best[1],
        "p_explore": args.p_explore,
        "features_before_pruning": len(vocab),
        "features_after_pruning": len(weights),
        "weights_before_pruning": int(np.count_nonzero(avg)),
        "weights_after_pruning": kept,
        "prune_threshold": thr,
        "created": now_iso(),
    }
    model = {"meta": meta, "templates": TEMPLATES, "classes": classes, "weights": weights}
    size = dump_json(model, path)
    parser = DepParser.load(path)  # official numbers: exported, rounded JSON
    tagger = Tagger.load(os.path.join(MODELS_DIR, "tagger.json"))
    results = {"dev_predicted_tags": eval_json(parser, dev_sents, dev_tags)}
    for bank in ("ewt", "gum"):
        ts = load_bank(bank, "test")
        results[f"{bank}_test_predicted_tags"] = eval_json(parser, ts, tag_with(tagger, ts))
        results[f"{bank}_test_gold_tags"] = eval_json(parser, ts, [s.xpos for s in ts])
    meta["accuracy"] = results
    size = dump_json(model, path)
    log("results", json.dumps(results))
    update_report("parser", {
        "training_sentences": len(train_sents), "training_tags": tag_source,
        "nonprojective_trees_lifted": nonproj, "lifts": lifts,
        "classes": len(classes), "templates": len(TEMPLATES),
        "epochs_run": args.epochs, "best_epoch": best[1], "history": history,
        "features_seen": n_seen, "features_before_pruning": len(vocab),
        "features_after_pruning": len(weights),
        "weights_before_pruning": meta["weights_before_pruning"], "weights_after_pruning": kept,
        "prune_threshold": thr, "pruning_search": tried, "file_bytes": size,
        "train_seconds": round(train_time, 1), **results,
    })


if __name__ == "__main__":
    main()
