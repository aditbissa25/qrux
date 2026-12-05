#!/usr/bin/env python3
"""Assemble a Qrux question dataset (train or test) from hand-written part files.

Each part file in --parts-dir is either
  * a ``.json`` file holding a JSON list of item objects, or
  * a ``.jsonl`` file with one item object per line.

Every item must carry: text, label, subject, form, difficulty
(``challenge`` is optional and only kept when true).

The script
  1. merges all parts (files read in sorted name order),
  2. validates fields / labels / forms / difficulty values,
  3. normalises whitespace,
  4. removes exact duplicates (case-insensitive) and near duplicates
     (lower-cased token-set Jaccard >= --jaccard, default 0.85),
     optionally also against items of other dataset files (--against),
  5. shuffles with a fixed seed and assigns ids <prefix>-0001, ...,
  6. writes the JSONL file and prints statistics.

Standard library only.

Example:
  python scripts/assemble_dataset.py --parts-dir data/_train_parts \
      --out data/train.jsonl --prefix tr
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

LABELS = ["definition", "explanation", "comparison", "application"]
FORMS = ["wh-question", "yes-no", "imperative", "how-question", "scenario", "compound"]
DIFFICULTIES = ["easy", "medium", "hard"]
SUBJECTS = [
    "Computer Networks", "Operating Systems", "DBMS", "Data Structures", "Algorithms",
    "Machine Learning", "Deep Learning", "NLP", "Statistics", "Probability",
    "Linear Algebra", "Calculus", "Physics", "Chemistry", "Biology",
    "Environmental Science", "Economics", "Accountancy", "Business Studies", "History",
    "Geography", "Political Science", "English Grammar/Literature", "Electrical Engineering",
    "Electronics", "Mechanical Engineering", "Civil Engineering", "Cloud Computing",
    "Cyber Security", "Software Engineering",
]
REQUIRED = ["text", "label", "subject", "form", "difficulty"]
TOKEN_RE = re.compile(r"[a-z0-9]+")


def normalise_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def token_set(text: str) -> frozenset:
    return frozenset(TOKEN_RE.findall(text.lower()))


def jaccard(a: frozenset, b: frozenset) -> float:
    if not a and not b:
        return 1.0
    inter = len(a & b)
    return inter / (len(a) + len(b) - inter)


def load_parts(parts_dir: Path) -> list[tuple[str, int, dict]]:
    files = sorted(p for p in parts_dir.iterdir() if p.suffix in (".json", ".jsonl"))
    if not files:
        sys.exit(f"error: no .json/.jsonl part files in {parts_dir}")
    out = []
    for f in files:
        raw = f.read_text(encoding="utf-8")
        if f.suffix == ".json":
            try:
                data = json.loads(raw)
            except json.JSONDecodeError as e:
                sys.exit(f"error: {f.name}: invalid JSON ({e})")
            if isinstance(data, dict) and "items" in data:
                data = data["items"]
            if not isinstance(data, list):
                sys.exit(f"error: {f.name}: expected a JSON list of items")
            for i, item in enumerate(data, 1):
                out.append((f.name, i, item))
        else:
            for i, line in enumerate(raw.splitlines(), 1):
                if line.strip():
                    try:
                        out.append((f.name, i, json.loads(line)))
                    except json.JSONDecodeError as e:
                        sys.exit(f"error: {f.name}:{i}: invalid JSON ({e})")
    return out


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def validate(items, strict_subjects: bool):
    errors, warnings, clean = [], [], []
    for fname, idx, item in items:
        where = f"{fname}#{idx}"
        if not isinstance(item, dict):
            errors.append(f"{where}: item is not an object")
            continue
        missing = [k for k in REQUIRED if not isinstance(item.get(k), str) or not item.get(k).strip()]
        if missing:
            errors.append(f"{where}: missing/empty fields {missing}")
            continue
        rec = {k: normalise_ws(item[k]) for k in REQUIRED}
        if rec["label"] not in LABELS:
            errors.append(f"{where}: bad label {rec['label']!r}")
        if rec["form"] not in FORMS:
            errors.append(f"{where}: bad form {rec['form']!r}")
        if rec["difficulty"] not in DIFFICULTIES:
            errors.append(f"{where}: bad difficulty {rec['difficulty']!r}")
        if rec["subject"] not in SUBJECTS:
            (errors if strict_subjects else warnings).append(f"{where}: unknown subject {rec['subject']!r}")
        extra = set(item) - set(REQUIRED) - {"challenge", "id"}
        if extra:
            warnings.append(f"{where}: ignoring extra fields {sorted(extra)}")
        if item.get("challenge") is True:
            rec["challenge"] = True
        n_words = len(rec["text"].split())
        if n_words < 3 or n_words > 45:
            warnings.append(f"{where}: unusual length ({n_words} words): {rec['text'][:60]!r}")
        rec["_src"] = where
        clean.append(rec)
    return clean, errors, warnings


def dedup(items, threshold: float, against: list[dict]):
    kept, removed = [], []
    seen_exact: dict[str, str] = {}
    kept_sets: list[tuple[frozenset, dict]] = []
    ext_sets = [(token_set(a["text"]), a) for a in against]
    ext_exact = {a["text"].lower(): a.get("id", "?") for a in against}
    # inverted index token -> list of positions in kept_sets / ext_sets for speed
    inv: dict[str, list[int]] = defaultdict(list)
    ext_inv: dict[str, list[int]] = defaultdict(list)
    for j, (s, _) in enumerate(ext_sets):
        for t in s:
            ext_inv[t].append(j)
    for rec in items:
        key = rec["text"].lower()
        if key in seen_exact:
            removed.append((rec, "exact", seen_exact[key], 1.0))
            continue
        if key in ext_exact:
            removed.append((rec, "exact-against", ext_exact[key], 1.0))
            continue
        ts = token_set(rec["text"])
        hit = None
        for index, pool, kind in ((inv, kept_sets, "near"), (ext_inv, ext_sets, "near-against")):
            cand = set()
            for t in ts:
                cand.update(index.get(t, ()))
            for j in cand:
                s, other = pool[j]
                sim = jaccard(ts, s)
                if sim >= threshold:
                    hit = (kind, other.get("_src", other.get("id", "?")) + " :: " + other["text"], sim)
                    break
            if hit:
                break
        if hit:
            removed.append((rec, hit[0], hit[1], hit[2]))
            continue
        seen_exact[key] = rec["_src"]
        pos = len(kept_sets)
        kept_sets.append((ts, rec))
        for t in ts:
            inv[t].append(pos)
        kept.append(rec)
    return kept, removed


def table(counter: Counter, order=None) -> str:
    keys = order if order else sorted(counter, key=lambda k: (-counter[k], k))
    total = sum(counter.values()) or 1
    width = max((len(str(k)) for k in keys), default=4)
    return "\n".join(f"  {k:<{width}}  {counter.get(k, 0):5d}  ({100 * counter.get(k, 0) / total:5.1f}%)" for k in keys)


def crosstab(items, row_key, col_key, rows, cols) -> str:
    c = Counter((it[row_key], it[col_key]) for it in items)
    w = max(len(r) for r in rows)
    head = " " * (w + 2) + "".join(f"{col[:11]:>12}" for col in cols)
    lines = [head]
    for r in rows:
        lines.append(f"  {r:<{w}}" + "".join(f"{c.get((r, col), 0):12d}" for col in cols))
    return "\n".join(lines)


def stats_report(items) -> str:
    lab = Counter(it["label"] for it in items)
    sub = Counter(it["subject"] for it in items)
    frm = Counter(it["form"] for it in items)
    dif = Counter(it["difficulty"] for it in items)
    lens = sorted(len(it["text"].split()) for it in items)
    parts = [
        f"total items: {len(items)}",
        "per label:\n" + table(lab, LABELS),
        "per form:\n" + table(frm, FORMS),
        "per difficulty:\n" + table(dif, DIFFICULTIES),
        "label x difficulty:\n" + crosstab(items, "label", "difficulty", LABELS, DIFFICULTIES),
        "label x form:\n" + crosstab(items, "label", "form", LABELS, FORMS),
        f"per subject ({len(sub)} subjects):\n" + table(sub),
        "words per question: min {} / median {} / mean {:.1f} / max {}".format(
            lens[0], lens[len(lens) // 2], sum(lens) / len(lens), lens[-1]) if lens else "",
    ]
    if any(it.get("challenge") for it in items):
        parts.append(f"challenge items: {sum(1 for it in items if it.get('challenge'))}")
    return "\n\n".join(parts)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parts-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--prefix", default="tr", help="id prefix, e.g. tr or te")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--jaccard", type=float, default=0.85, help="near-duplicate threshold")
    ap.add_argument("--against", type=Path, action="append", default=[],
                    help="other dataset .jsonl whose items must not be (near-)duplicated; repeatable")
    ap.add_argument("--strict-subjects", action="store_true", help="fail on subjects outside the 30-subject list")
    ap.add_argument("--stats-out", type=Path, help="also write the statistics report to this file")
    ap.add_argument("--show-removed", action="store_true", help="list every removed duplicate")
    args = ap.parse_args(argv)

    raw = load_parts(args.parts_dir)
    items, errors, warnings = validate(raw, args.strict_subjects)
    for w in warnings:
        print("warning:", w, file=sys.stderr)
    if errors:
        for e in errors:
            print("error:", e, file=sys.stderr)
        print(f"{len(errors)} validation error(s); nothing written.", file=sys.stderr)
        return 1

    against = []
    for p in args.against:
        against.extend(load_jsonl(p))
    kept, removed = dedup(items, args.jaccard, against)

    rng = random.Random(args.seed)
    rng.shuffle(kept)
    width = max(4, len(str(len(kept))))
    out_rows = []
    for n, rec in enumerate(kept, 1):
        row = {"id": f"{args.prefix}-{n:0{width}d}", "text": rec["text"], "label": rec["label"],
               "subject": rec["subject"], "form": rec["form"], "difficulty": rec["difficulty"]}
        if rec.get("challenge"):
            row["challenge"] = True
        out_rows.append(row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for row in out_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    kinds = Counter(r[1] for r in removed)
    print(f"read {len(raw)} items from {args.parts_dir}; removed {len(removed)} duplicate(s) {dict(kinds)}")
    if args.show_removed or len(removed) <= 40:
        for rec, kind, other, sim in removed:
            print(f"  [{kind} {sim:.2f}] {rec['_src']} :: {rec['text']}\n      ~ {other}")
    report = stats_report(out_rows)
    print(f"wrote {len(out_rows)} items -> {args.out}\n")
    print(report)
    if args.stats_out:
        args.stats_out.write_text(report + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
