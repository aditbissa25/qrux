"""Qrux web server: the Python NLP engine behind a JSON API, plus the built web app.

    python server.py              # http://127.0.0.1:5000  (serves web/dist + /api/*)
    python server.py --port 8000

Every request is logged to the terminal with a compact trace of the pipeline
(tokens, POS tags, root, CFG frame, prediction and per-stage timings), so the
"background working" of the system can be watched live during a demo.

The API is stateless, so it also runs unchanged as a serverless function
(api/index.py on Vercel).  Per-user state travels with each request in an optional
``ctx`` object:
    ctx.grammar      - an edited question grammar from the Grammar Studio
    ctx.corrections  - [{text, label}, ...] the user taught in the Teach view
The server rebuilds that state deterministically (and caches it), so two
identical contexts always give identical answers.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import threading
import time
from collections import OrderedDict

from flask import Flask, jsonify, request, send_from_directory

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from qrux_nlp.classifier import LABELS, SoftmaxModel, metrics  # noqa: E402
from qrux_nlp.earley import CFG  # noqa: E402
from qrux_nlp.pipeline import Engine  # noqa: E402

MODELS = os.path.join(ROOT, "models")
DATA = os.path.join(ROOT, "data")
DIST = os.path.join(ROOT, "web", "dist")
REPORTS = {"eval_report", "core_report", "corpus_stats"}

app = Flask(__name__, static_folder=None)
app.json.sort_keys = False

_engine = None
_lock = threading.RLock()
_ctx_cache = OrderedDict()   # context hash -> (cfg or None, model or None)
_datasets = None
_reports = {}
_coverage_cache = OrderedDict()   # (grammar hash, split) -> coverage result

# ------------------------------------------------------------------ logging --
COLOR = sys.stdout.isatty() or os.environ.get("FORCE_COLOR") == "1"
LAB_COL = {"definition": "34", "explanation": "32", "comparison": "33", "application": "35"}


def c(code, s):
    return f"\033[{code}m{s}\033[0m" if COLOR else str(s)


def trace(a, route):
    p = a["prediction"]
    toks = " ".join(f"{t['text']}/{t['xpos']}" for t in a["tokens"])
    root = a["tokens"][a["root"]]["text"] if a["root"] >= 0 else "-"
    tm = a["timings"]
    lab = p["label"]
    print(f"  {c('2', route)} {c('1', a['text'][:80])}", flush=True)
    print(f"    tokens  {toks[:150]}", flush=True)
    print(f"    parse   root={root!r}  cfg={a['cfg']['rule'] or 'no frame'}", flush=True)
    print(f"    label   {c('1;' + LAB_COL.get(lab, '37'), lab)}  p={p['confidence']:.3f}  margin={p['margin']:.3f}"
          f"{c('31', '  AMBIGUOUS') if p['ambiguous'] else ''}  decided_by={p['sources']['decided_by']}", flush=True)
    print(c("2", f"    timing  tok {tm['tokenize']:.2f} | tag {tm['tag']:.2f} | lemma {tm['lemmatize']:.2f} | parse {tm['parse']:.2f}"
                 f" | cfg {tm['cfg']:.2f} | feat {tm['features']:.2f} | clf {tm['classify']:.2f} | total {tm['total']:.2f} ms"), flush=True)


# ------------------------------------------------------------------- engine --
def engine():
    global _engine
    if _engine is None:
        t = time.perf_counter()
        _engine = Engine(MODELS)
        print(c("1;36", f"[qrux] engine loaded in {time.perf_counter() - t:.2f}s "
                        f"(tagger, parser, lemmatizer, grammar, classifier)"), flush=True)
    return _engine


def datasets():
    global _datasets
    if _datasets is None:
        _datasets = {}
        for name in ("train", "test"):
            with open(os.path.join(DATA, name + ".jsonl"), encoding="utf-8") as fh:
                _datasets[name] = [json.loads(l) for l in fh if l.strip()]
    return _datasets


def report(name):
    if name not in _reports:
        with open(os.path.join(MODELS, name + ".json"), encoding="utf-8") as fh:
            _reports[name] = json.load(fh)
    return _reports[name]


def _ctx_state(ctx):
    """(cfg, model) for a request context; None = engine default."""
    eng = engine()
    ctx = ctx or {}
    grammar = ctx.get("grammar")
    if grammar is not None and grammar == eng.default_grammar:
        grammar = None
    corrections = [c_ for c_ in (ctx.get("corrections") or []) if c_.get("label") in LABELS and c_.get("text")]
    if grammar is None and not corrections:
        return None, None
    key = hashlib.sha1(json.dumps([grammar, corrections], sort_keys=True).encode()).hexdigest()
    hit = _ctx_cache.get(key)
    if hit is not None:
        _ctx_cache.move_to_end(key)
        return hit
    cfg = None
    if grammar is not None:
        cfg = CFG(grammar)
        if cfg.grammar is None:
            cfg = None  # invalid grammar: keep the default one
    model = None
    if corrections:
        model = SoftmaxModel.from_json(eng.clf)
        saved_model, saved_cfg = eng.model, eng.cfg
        try:
            eng.model = model
            if cfg is not None:
                eng.cfg = cfg
            for it in corrections:
                eng.learn(it["text"], it["label"])
        finally:
            eng.model, eng.cfg = saved_model, saved_cfg
    _ctx_cache[key] = (cfg, model)
    if len(_ctx_cache) > 64:
        _ctx_cache.popitem(last=False)
    return cfg, model


class using:
    """Run engine calls with a request's grammar / taught model swapped in."""

    def __init__(self, ctx):
        self.ctx = ctx

    def __enter__(self):
        _lock.acquire()
        eng = engine()
        self.saved = (eng.cfg, eng.model)
        cfg, model = _ctx_state(self.ctx)
        if cfg is not None:
            eng.cfg = cfg
        if model is not None:
            eng.model = model
        return eng

    def __exit__(self, *exc):
        eng = engine()
        eng.cfg, eng.model = self.saved
        _lock.release()
        return False


def body():
    return request.get_json(silent=True) or {}


def items_from(b):
    if isinstance(b.get("items"), list):
        return b["items"]
    split = b.get("split") or (b.get("items") or {}).get("split")
    if split in ("train", "test"):
        return datasets()[split]
    return []


@app.errorhandler(Exception)
def on_error(e):
    code = getattr(e, "code", 500)
    if not isinstance(code, int):
        code = 500
    print(c("31", f"[qrux] error: {e}"), flush=True)
    return jsonify({"ok": False, "error": str(e)}), code


# --------------------------------------------------------------------- API --
@app.get("/api/health")
def health():
    return jsonify({"ok": True, "engine": "python", "version": "1.0.0"})


@app.get("/api/info")
def info():
    eng = engine()
    return jsonify({"info": eng.info, "grammar": eng.default_grammar,
                    "templates_meta": eng.templates.get("meta", {})})


@app.get("/api/reports/<name>")
def get_report(name):
    if name not in REPORTS:
        return jsonify({"ok": False, "error": "unknown report"}), 404
    return jsonify(report(name))


@app.get("/api/datasets")
def get_datasets():
    return jsonify(datasets())


@app.post("/api/analyze")
def analyze():
    b = body()
    with using(b.get("ctx")) as eng:
        a = eng.analyze(b.get("text", ""))
    trace(a, "analyze")
    return jsonify(a)


@app.post("/api/analyze-many")
def analyze_many():
    b = body()
    with using(b.get("ctx")) as eng:
        out = [eng.analyze(t, cache=True) for t in b.get("texts", [])]
    print(f"  {c('2', 'analyze-many')} {len(out)} questions", flush=True)
    return jsonify(out)


@app.post("/api/segment")
def segment():
    return jsonify(engine().segment_paper(body().get("text", "")))


@app.post("/api/audit")
def audit():
    b = body()
    with using(b.get("ctx")) as eng:
        r = eng.audit_paper(b.get("text", ""), b.get("target"))
    print(f"  {c('2', 'audit')} {len(r['items'])} questions | mix " +
          " ".join(f"{k[:4]}={v:.0%}" for k, v in r["mix"].items()) +
          f" | balance {r['balance']['score0to100']}/100 | {len(r['issues'])} issues", flush=True)
    return jsonify(r)


@app.post("/api/transform")
def transform():
    b = body()
    with using(b.get("ctx")) as eng:
        r = eng.transform(b.get("text", ""), b.get("target", "comparison"))
    ok = sum(1 for x in r["candidates"] if x["verified"])
    print(f"  {c('2', 'transform')} -> {r['target']}: {len(r['candidates'])} candidates, {ok} verified by the classifier", flush=True)
    return jsonify(r)


@app.post("/api/blueprint")
def blueprint():
    b = body()
    with using(b.get("ctx")) as eng:
        r = eng.blueprint(b.get("text", ""))
    print(f"  {c('2', 'blueprint')} {r['label']} | concepts {r['concepts'][:3]} | {len(r['sections'])} sections", flush=True)
    return jsonify(r)


@app.post("/api/learn")
def learn():
    """Teach one correction on top of the corrections already in ctx."""
    b = body()
    with using(b.get("ctx")) as eng:
        base = eng.model
        model = copy.deepcopy(base)
        eng.model = model
        r = eng.learn(b.get("text", ""), b.get("label"))
    print(f"  {c('2', 'learn')} {b.get('text', '')[:60]!r} -> {b.get('label')}: {r['predicted_before']} -> "
          f"{r['predicted_after']} after {r['updates']} gradient step(s)", flush=True)
    return jsonify(r)


@app.post("/api/grammar/compile")
def grammar_compile():
    """Compile a grammar text and report errors with line numbers (nothing is stored)."""
    res = CFG(engine().default_grammar).set(body().get("text", ""))
    print(f"  {c('2', 'grammar')} compile: {'ok, ' + str(res['rules']) + ' rules' if res['ok'] else str(len(res['errors'])) + ' error(s)'}", flush=True)
    return jsonify(res)


def _coverage(split, grammar=None):
    eng = engine()
    g = grammar if grammar is not None else eng.default_grammar
    key = (hashlib.sha1(g.encode()).hexdigest(), split)
    if key in _coverage_cache:
        return _coverage_cache[key], True
    with using({"grammar": grammar} if grammar is not None else None) as e:
        r = e.grammar_coverage(datasets()[split])
    _coverage_cache[key] = r
    if len(_coverage_cache) > 32:
        _coverage_cache.popitem(last=False)
    return r, False


@app.post("/api/grammar/coverage")
def grammar_coverage():
    b = body()
    split = b.get("split") or (b.get("items") or {}).get("split")
    if split in ("train", "test"):
        r, cached = _coverage(split, (b.get("ctx") or {}).get("grammar"))
        print(f"  {c('2', 'grammar')} coverage on {split}: {r['coverage']:.1%}, precision {r['precision']:.1%}"
              f"{' (cached)' if cached else ''}", flush=True)
        return jsonify(r)
    with using(b.get("ctx")) as eng:
        r = eng.grammar_coverage(items_from(b))
    print(f"  {c('2', 'grammar')} coverage {r['coverage']:.1%} precision {r['precision']:.1%} on {r['total']} questions", flush=True)
    return jsonify(r)


@app.post("/api/evaluate")
def evaluate():
    """Evaluate a slice [start, end) of a split (the UI walks the slices to show progress)."""
    b = body()
    items = items_from(b)
    start, end = int(b.get("start", 0)), int(b.get("end", len(items)))
    part = items[start:end]
    t = time.perf_counter()
    with using(b.get("ctx")) as eng:
        r = eng.evaluate(part)
    r["ms"] = (time.perf_counter() - t) * 1000
    r["start"], r["end"], r["total"] = start, min(end, len(items)), len(items)
    print(f"  {c('2', 'evaluate')} items {start}-{r['end']} of {len(items)}: {r['accuracy']:.1%} correct", flush=True)
    return jsonify(r)


@app.post("/api/confusion-cell")
def confusion_cell():
    b = body()
    gold, pred = b.get("gold"), b.get("pred")
    rows = [x for x in datasets()[b.get("split", "test")] if x["label"] == gold]
    out = []
    with using(b.get("ctx")) as eng:
        for x in rows:
            a = eng.analyze(x["text"], cache=True)
            if a["prediction"]["label"] == pred:
                out.append({**x, "probs": a["prediction"]["probs"], "confidence": a["prediction"]["confidence"]})
    return jsonify(out)


# ------------------------------------------------------------- web app --
@app.get("/")
@app.get("/<path:path>")
def web(path="index.html"):
    if path.startswith("api/"):
        return jsonify({"ok": False, "error": "unknown endpoint"}), 404
    if not os.path.isdir(DIST):
        return ("Qrux API is running. Build the web app with:  cd web && npm install && npm run build", 200,
                {"Content-Type": "text/plain"})
    full = os.path.join(DIST, path)
    if not os.path.isfile(full):
        path = "index.html"
    return send_from_directory(DIST, path)


def main():
    ap = argparse.ArgumentParser(description="Qrux web server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 5000)))
    args = ap.parse_args()
    engine()

    def warm_up():
        t = time.perf_counter()
        for split in ("test", "train"):
            _coverage(split)
        print(c("2", f"[qrux] warm-up done: {sum(len(v) for v in datasets().values())} questions parsed "
                     f"in {time.perf_counter() - t:.1f}s"), flush=True)
    threading.Thread(target=warm_up, daemon=True).start()
    print(c("1", f"[qrux] serving on http://{args.host}:{args.port}  (web app {'found' if os.path.isdir(DIST) else 'not built'})"), flush=True)
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
