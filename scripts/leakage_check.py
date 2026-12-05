#!/usr/bin/env python3
"""Train/test leakage check for the Qrux question datasets (standard library only).

For every test item the script computes the maximum lower-cased token-set
Jaccard similarity against all train items (same tokenisation as
``scripts/assemble_dataset.py``: ``[a-z0-9]+``).  Items at or above the
threshold (default 0.7) are reported as leaked.

It writes a JSON report with
  * a histogram of the per-test-item maximum similarity (bins of 0.1),
  * summary statistics (mean / median / p90 / p99 / max),
  * the currently flagged items (should be empty for a final test set),
  * the items that were removed and replaced earlier (read from --removed-log),
  * the closest test/train pairs for inspection.

Exit status is 1 when flagged items remain, so it can gate a pipeline.

Example:
  python scripts/leakage_check.py --test data/test.jsonl --train data/train.jsonl \
      --out data/leakage_report.json
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

TOKEN_RE = re.compile(r"[a-z0-9]+")


def token_set(text: str) -> frozenset:
    return frozenset(TOKEN_RE.findall(text.lower()))


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def nearest(test_rows: list[dict], train_rows: list[dict]) -> list[tuple[dict, dict | None, float]]:
    train_sets = [token_set(r["text"]) for r in train_rows]
    inv: dict[str, list[int]] = defaultdict(list)
    for j, s in enumerate(train_sets):
        for t in s:
            inv[t].append(j)
    out = []
    for row in test_rows:
        ts = token_set(row["text"])
        cand = set()
        for t in ts:
            cand.update(inv.get(t, ()))
        best, best_j = 0.0, None
        for j in cand:
            s = train_sets[j]
            inter = len(ts & s)
            sim = inter / (len(ts) + len(s) - inter) if (ts or s) else 1.0
            if sim > best or (sim == best and best_j is not None and j < best_j):
                best, best_j = sim, j
        out.append((row, train_rows[best_j] if best_j is not None else None, best))
    return out


def histogram(values: list[float], width: float = 0.1) -> dict[str, int]:
    nbins = int(round(1 / width))
    counts = [0] * nbins
    for v in values:
        counts[min(int(v / width + 1e-9), nbins - 1)] += 1
    return {f"{i * width:.1f}-{(i + 1) * width:.1f}": c for i, c in enumerate(counts)}


def pct(values: list[float], q: float) -> float:
    s = sorted(values)
    if not s:
        return 0.0
    k = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[k]


def pair(row: dict, tr: dict | None, sim: float) -> dict:
    return {
        "test_id": row.get("id"), "test_text": row["text"], "test_label": row["label"],
        "train_id": tr.get("id") if tr else None, "train_text": tr["text"] if tr else None,
        "train_label": tr["label"] if tr else None, "jaccard": round(sim, 4),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", type=Path, default=Path("data/test.jsonl"))
    ap.add_argument("--train", type=Path, default=Path("data/train.jsonl"))
    ap.add_argument("--threshold", type=float, default=0.7)
    ap.add_argument("--out", type=Path, default=Path("data/leakage_report.json"))
    ap.add_argument("--removed-log", type=Path,
                    help="JSON list of items removed/replaced in earlier rounds, embedded in the report")
    ap.add_argument("--top", type=int, default=15, help="how many closest pairs to list")
    args = ap.parse_args(argv)

    test_rows = load_jsonl(args.test)
    train_rows = load_jsonl(args.train)
    res = nearest(test_rows, train_rows)
    sims = [s for _, _, s in res]
    flagged = [pair(r, t, s) for r, t, s in res if s >= args.threshold]
    closest = sorted(res, key=lambda x: -x[2])[: args.top]
    removed = []
    if args.removed_log and args.removed_log.exists():
        removed = json.loads(args.removed_log.read_text(encoding="utf-8"))

    report = {
        "meta": {
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "test_file": str(args.test), "train_file": str(args.train),
            "similarity": "max lower-cased token-set Jaccard ([a-z0-9]+ tokens) of each test item vs all train items",
            "threshold": args.threshold,
        },
        "n_test": len(test_rows),
        "n_train": len(train_rows),
        "max_similarity_histogram": histogram(sims),
        "max_similarity_stats": {
            "mean": round(statistics.fmean(sims), 4) if sims else 0.0,
            "median": round(statistics.median(sims), 4) if sims else 0.0,
            "p90": round(pct(sims, 0.90), 4),
            "p99": round(pct(sims, 0.99), 4),
            "max": round(max(sims), 4) if sims else 0.0,
        },
        "n_at_or_above_threshold": len(flagged),
        "n_at_or_above": {f"{t:.1f}": sum(1 for s in sims if s >= t) for t in (0.5, 0.6, 0.7, 0.8, 0.9)},
        "flagged_items": flagged,
        "removed_items": removed,
        "n_removed_and_replaced": len(removed),
        "closest_pairs": [pair(r, t, s) for r, t, s in closest],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"test={len(test_rows)} train={len(train_rows)} threshold={args.threshold}")
    print("max-similarity histogram:")
    for k, v in report["max_similarity_histogram"].items():
        print(f"  {k}: {v}")
    print("stats:", report["max_similarity_stats"])
    print(f"flagged (>= {args.threshold}): {len(flagged)}")
    for f in flagged:
        print(f"  [{f['jaccard']:.2f}] {f['test_id']} ({f['test_label']}) {f['test_text']}\n"
              f"        ~ {f['train_id']} ({f['train_label']}) {f['train_text']}")
    print(f"report -> {args.out}")
    return 1 if flagged else 0


if __name__ == "__main__":
    sys.exit(main())
