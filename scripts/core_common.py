"""Shared helpers for the CORE training / evaluation scripts."""

from __future__ import annotations

import json
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from qrux_nlp.conllu import read_conllu  # noqa: E402

UD_DIR = os.path.join(ROOT, "data", "ud")
MODELS_DIR = os.path.join(ROOT, "models")

TREEBANKS = {
    "ewt": "en_ewt-ud-{split}.conllu",
    "gum": "en_gum-ud-{split}.conllu",
}


def load_split(split, banks=("ewt", "gum")):
    out = []
    for b in banks:
        out.extend(read_conllu(os.path.join(UD_DIR, TREEBANKS[b].format(split=split))))
    return out


def load_bank(bank, split):
    return read_conllu(os.path.join(UD_DIR, TREEBANKS[bank].format(split=split)))


def r6(x: float) -> float:
    """Round to 6 decimals (contract) and normalise -0.0 to 0.0."""
    v = round(float(x), 6)
    return 0.0 if v == 0 else v


def dump_json(obj, path):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, separators=(",", ":"))
    return os.path.getsize(path)


def now_iso():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def update_report(section: str, data: dict):
    """Merge ``data`` into models/core_report.json under ``section``."""
    path = os.path.join(MODELS_DIR, "core_report.json")
    rep = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            rep = json.load(fh)
    rep[section] = data
    rep["updated_at"] = now_iso()
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1, sort_keys=False)


def isfinite(x):
    return not (math.isnan(x) or math.isinf(x))
