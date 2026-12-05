"""Qrux command-line interface: watch every stage of the pipeline in the terminal.

    python cli.py                                   interactive: type questions, see each stage
    python cli.py "Differentiate between TCP and UDP."
    python cli.py --demo [--n 8] [--seed 3]          random questions from the held-out test set
    python cli.py --paper exam.txt                   audit a whole question paper
    python cli.py --transform "What is TCP?" --to comparison
    python cli.py --blueprint "Compare TCP and UDP."
    python cli.py --eval                             re-run the held-out evaluation
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from qrux_nlp.classifier import LABELS  # noqa: E402

USE_COLOR = (sys.stdout.isatty() or os.environ.get("FORCE_COLOR") == "1") and os.environ.get("NO_COLOR") is None
LCOL = {"definition": "38;5;75", "explanation": "38;5;78", "comparison": "38;5;215", "application": "38;5;177"}
W = min(shutil.get_terminal_size((100, 30)).columns, 110)


def c(code, s):
    return f"\033[{code}m{s}\033[0m" if USE_COLOR else str(s)


def rule(title=""):
    line = "─" * max(0, W - len(title) - 3)
    print(c("2", "── ") + c("1", title) + " " + c("2", line))


def bar(p, width=28):
    n = int(round(p * width))
    return "█" * n + c("2", "·" * (width - n))


def ascii_dep_tree(tokens):
    kids = {t["i"]: [] for t in tokens}
    root = None
    for t in tokens:
        if t["head"] == -1:
            root = t["i"]
        else:
            kids[t["head"]].append(t["i"])
    out = []

    def walk(i, prefix, last, first=False):
        t = tokens[i]
        conn = "" if first else ("└─ " if last else "├─ ")
        out.append(prefix + conn + c("1", t["text"]) + c("2", f"  {t['deprel']}  {t['xpos']}"))
        ch = kids[i]
        for k, j in enumerate(ch):
            walk(j, prefix + ("" if first else ("   " if last else "│  ")), k == len(ch) - 1)

    if root is not None:
        walk(root, "", True, first=True)
    return out


def ascii_cfg_tree(node, tokens, prefix="", last=True, first=True, out=None):
    out = [] if out is None else out
    conn = "" if first else ("└─ " if last else "├─ ")
    if "token" in node:
        t = tokens[node["token"]]
        out.append(prefix + conn + c("2", node["label"]) + " " + c("1", t["text"]))
        return out
    out.append(prefix + conn + c("38;5;180", node["label"]))
    ch = node.get("children", [])
    for k, n in enumerate(ch):
        ascii_cfg_tree(n, tokens, prefix + ("" if first else ("   " if last else "│  ")), k == len(ch) - 1, False, out)
    return out


def show(a, verbose=True):
    p = a["prediction"]
    lab = p["label"]
    print()
    rule("Question")
    print("  " + c("1", a["text"]))
    if verbose:
        rule("1  Tokens · lemmas · POS tags")
        print(c("2", f"  {'#':>2}  {'token':<16}{'lemma':<16}{'UPOS':<7}{'XPOS':<6}{'head':>5}  relation"))
        for t in a["tokens"]:
            head = "ROOT" if t["head"] == -1 else str(t["head"])
            print(f"  {t['i']:>2}  {t['text']:<16}{t['lemma']:<16}{t['upos']:<7}{t['xpos']:<6}{head:>5}  {t['deprel']}")
        rule("2  Dependency tree")
        for line in ascii_dep_tree(a["tokens"]):
            print("  " + line)
        rule("3  Question grammar (CFG, Earley parser)")
        if a["cfg"]["matched"]:
            print("  frame  " + c("38;5;180", a["cfg"]["rule"]))
            if a["cfg"].get("tree"):
                for line in ascii_cfg_tree(a["cfg"]["tree"], a["tokens"])[:28]:
                    print("  " + line)
        else:
            print(c("2", "  no question frame matched (the classifier decides on the other features)"))
        rule("4  Features → softmax classifier")
        print(c("2", f"  {len(a['features'])} active features; strongest evidence for '{lab}':"))
        for e in p["explanation"][:7]:
            sign = c("32", "+") if e["contribution"] > 0 else c("31", "−")
            print(f"    {sign} {e['feature']:<40} {e['contribution']:+.3f}")
    rule("Result")
    for l in LABELS:
        pr = p["probs"][l]
        mark = c("1;" + LCOL[l], f"{l:<12}") if l == lab else f"{l:<12}"
        print(f"  {mark} {bar(pr)} {pr * 100:6.2f}%")
    b = a["bloom"]
    amb = c("31", "  ambiguous (margin below threshold)") if p["ambiguous"] else ""
    print(f"\n  → {c('1;' + LCOL[lab], lab.upper())}   Bloom L{b.get('level')} {b.get('name')}   "
          f"confidence {p['confidence']:.3f}   margin {p['margin']:.3f}{amb}")
    src = p["sources"]
    print(c("2", f"    classifier: {src['ml']}   grammar: {src['cfg'] or '—'}   decided by: {src['decided_by']}"))
    if len(a["clauses"]) > 1:
        print(c("2", "    clauses: ") + " | ".join(f"{cl['text']!r} → {cl['label']}" for cl in a["clauses"]))
    if a["concepts"]:
        print(c("2", "    concepts: " + ", ".join(a["concepts"])))
    tm = a["timings"]
    print(c("2", f"    time: tokenize {tm['tokenize']:.2f} · tag {tm['tag']:.2f} · lemmatize {tm['lemmatize']:.2f} · "
                 f"parse {tm['parse']:.2f} · cfg {tm['cfg']:.2f} · features {tm['features']:.2f} · "
                 f"classify {tm['classify']:.2f} = {tm['total']:.2f} ms"))


def load_engine():
    t = time.perf_counter()
    from qrux_nlp.pipeline import Engine
    eng = Engine()
    info = eng.info
    m = info["models"]
    print(c("1;36", "Qrux") + c("2", f" — question intelligence engine (loaded in {time.perf_counter() - t:.2f}s)"))
    print(c("2", f"  tagger UPOS {m['tagger'].get('ewt_test', {}).get('upos_acc', 0) * 100:.1f}% · parser UAS {m['parser'].get('ewt_test_predicted_tags', {}).get('uas', 0) * 100:.1f}% · grammar {m['grammar']['rules']} rules · "
                 f"classifier {m['classifier']['n_features']} features, held-out accuracy "
                 f"{(m['classifier']['accuracy'] or 0) * 100:.1f}%"))
    return eng


def main():
    ap = argparse.ArgumentParser(description="Qrux — classify educational questions and see why.")
    ap.add_argument("question", nargs="?")
    ap.add_argument("--demo", action="store_true", help="analyse random questions from the held-out test set")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--paper", help="audit a question paper (text file)")
    ap.add_argument("--transform", metavar="QUESTION")
    ap.add_argument("--to", choices=LABELS, default="comparison")
    ap.add_argument("--blueprint", metavar="QUESTION")
    ap.add_argument("--eval", action="store_true", help="re-run the evaluation on data/test.jsonl")
    ap.add_argument("--brief", action="store_true", help="only the result, not every stage")
    args = ap.parse_args()
    eng = load_engine()

    if args.eval:
        items = [json.loads(l) for l in open(os.path.join(ROOT, "data", "test.jsonl"), encoding="utf-8")]
        t = time.perf_counter()
        m = eng.evaluate(items)
        rule(f"Held-out evaluation · {len(items)} questions · {time.perf_counter() - t:.1f}s")
        acc_s = "%.2f%%" % (m["accuracy"] * 100)
        f1_s = "%.4f" % m["macro_f1"]
        print(f"  accuracy {c('1', acc_s)}   macro-F1 {c('1', f1_s)}\n")
        print(c("2", f"  {'':<13}{'precision':>10}{'recall':>9}{'F1':>8}{'n':>6}"))
        for l in LABELS:
            pc = m["per_class"][l]
            print(f"  {c(LCOL[l], f'{l:<13}')}{pc['precision']:>10.3f}{pc['recall']:>9.3f}{pc['f1']:>8.3f}{pc['support']:>6}")
        print(c("2", "\n  confusion matrix (rows = gold, columns = predicted)"))
        print("  " + " " * 13 + "".join(f"{l[:6]:>8}" for l in LABELS))
        for i, l in enumerate(LABELS):
            print(f"  {l:<13}" + "".join((c("1", f"{v:>8}") if i == j else f"{v:>8}") for j, v in enumerate(m["confusion"][i])))
        print(c("2", f"\n  {len(m['errors'])} errors; first five:"))
        for e in m["errors"][:5]:
            print(f"    gold {e['gold']:<12} pred {e['pred']:<12} {e['text'][:70]}")
        return

    if args.paper:
        r = eng.audit_paper(open(args.paper, encoding="utf-8").read())
        rule(f"Paper audit · {len(r['items'])} questions")
        for it in r["items"]:
            p = it["analysis"]["prediction"]
            lab_s = "%-12s" % p["label"]
            print(f"  Q{it['number']:<6} {c(LCOL[p['label']], lab_s)} {p['confidence']:.2f}  {it['text'][:70]}")
        print()
        for l in LABELS:
            print(f"  {l:<12} {bar(r['mix'][l], 20)} {r['mix'][l] * 100:5.1f}%   target {r['target'][l] * 100:5.1f}%")
        print(f"\n  balance score {c('1', r['balance']['score0to100'])}/100  (1 − Jensen–Shannon divergence {r['balance']['jsd']:.3f})")
        for s in r["suggestions"]:
            print(c("2", "  suggestion: ") + s["message"])
        for i in r["issues"]:
            print(c("33", f"  ! {i['message']}"))
        return

    if args.transform:
        r = eng.transform(args.transform, args.to)
        rule(f"Shift → {args.to}")
        print(c("2", f"  source reads as {r['source_label']}; concepts {r['concepts']}; partner from {r['partner_source'] or '—'}"))
        for cand in r["candidates"]:
            ok = c("32", "✓ verified") if cand["verified"] else c("31", "✗ " + cand["predicted"])
            print(f"  {ok:<20} {cand['question']}")
        return

    if args.blueprint:
        r = eng.blueprint(args.blueprint)
        rule(f"Answer blueprint · {r['label']} · suggested {r['suggested_marks']} marks")
        for k, s in enumerate(r["sections"], 1):
            print(f"  {k}. {c('1', s['title'])} — {s['guidance']}")
            if s.get("items"):
                print(c("2", "     " + ", ".join(s["items"])))
        return

    if args.demo:
        items = [json.loads(l) for l in open(os.path.join(ROOT, "data", "test.jsonl"), encoding="utf-8")]
        rng = random.Random(args.seed)
        for it in rng.sample(items, args.n):
            a = eng.analyze(it["text"])
            show(a, verbose=not args.brief)
            ok = a["prediction"]["label"] == it["label"]
            print("  " + (c("32", "✓ matches the annotated label") if ok else c("31", f"✗ annotated as {it['label']}")))
        return

    if args.question:
        show(eng.analyze(args.question), verbose=not args.brief)
        return

    print(c("2", "Type a question (empty line or Ctrl-D to quit)."))
    while True:
        try:
            q = input(c("1;36", "\nqrux› "))
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q.strip():
            break
        show(eng.analyze(q), verbose=not args.brief)


if __name__ == "__main__":
    main()
