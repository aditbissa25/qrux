"""Qrux engine: the full question-analysis pipeline behind the CLI and the web API.

    from qrux_nlp.pipeline import Engine
    eng = Engine()                       # loads models/ (tagger, parser, lemma, grammar,
    a = eng.analyze("Compare TCP and UDP.")   # classifier, templates)
"""
from __future__ import annotations

import json
import math
import os
import time
from collections import OrderedDict

from .classifier import LABELS, SoftmaxModel, metrics
from .earley import BLOOM_RANK, CFG
from .features import extract_features, lexicon_from_json, FEATURE_GROUPS, norm_lemma
from .segment import segment_paper
from .syntax import content_tokens, extract_concepts, noun_chunks, split_clauses
from . import transform as _transform
from . import blueprint as _blueprint
from . import audit as _audit

VERSION = "1.0.0"
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODELS = os.path.join(REPO, "models")
DEFAULT_GRAMMAR = os.path.join(REPO, "qrux_nlp", "grammar", "question.cfg")
CORE_CACHE_SIZE = 20000


def _now():
    return time.perf_counter() * 1000.0


def _read_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def argmax(p):
    best = 0
    for k in range(1, len(p)):
        if p[k] > p[best]:
            best = k
    return best


class _GrammarAPI:
    def __init__(self, engine):
        self._e = engine

    @property
    def text(self):
        return self._e.cfg.text

    def set(self, text):
        return self._e.cfg.set(text)

    def reset(self):
        return self._e.cfg.set(self._e.default_grammar)

    def coverage(self, items):
        return self._e.grammar_coverage(items)


class Engine:
    def __init__(self, models_dir=None, core=None, require_classifier=True):
        self.models_dir = models_dir or DEFAULT_MODELS
        if core is None:
            from .core import CoreNLP
            core = CoreNLP.load(self.models_dir)
        self.core = core
        gpath = os.path.join(self.models_dir, "grammar.cfg")
        if not os.path.exists(gpath):
            gpath = DEFAULT_GRAMMAR
        with open(gpath, encoding="utf-8") as fh:
            self.default_grammar = fh.read()
        self.cfg = CFG(self.default_grammar)
        if self.cfg.grammar is None:
            res = self.cfg.set(self.default_grammar)
            raise ValueError("grammar.cfg does not compile: %r" % res["errors"][:3])
        self.grammar = _GrammarAPI(self)
        self._core_cache = OrderedDict()
        self.clf = _read_json(os.path.join(self.models_dir, "classifier.json"))
        self.templates = _read_json(os.path.join(self.models_dir, "templates.json"), {}) or {}
        if self.clf is None and require_classifier:
            raise FileNotFoundError("models/classifier.json missing - run scripts/train_classifier.py")
        if self.clf is not None:
            self.model = SoftmaxModel.from_json(self.clf)
            self.lexicon = lexicon_from_json(self.clf["cue_lexicon"])
            self.groups = self.clf["feature_groups"]
            self.margin_threshold = float(self.clf["ambiguity"]["threshold"])
            self.decision = self.clf.get("decision", {})
            self.bloom = self.clf["bloom"]
            self.idf = self.clf.get("idf", {"n_docs": 0, "df": {}})
        else:
            self.model = None
            self.lexicon = None
            self.groups = FEATURE_GROUPS
            self.margin_threshold = 0.0
            self.decision = {}
            self.bloom = {}
            self.idf = {"n_docs": 0, "df": {}}
        self.generic_nouns = set(self.templates.get("generic_nouns", []))
        # instruction verbs (define, explain, compare, calculate ...): the cue-lexicon verbs
        # learned from the training data; they are never part of a concept
        self.instruction_words = frozenset(
            row[0] for lab in LABELS for row in ((self.clf or {}).get("cue_lexicon") or {}).get("verbs", {}).get(lab, []))
        self.stopwords = frozenset(self.core.lemmatizer.stopwords) if hasattr(self.core, "lemmatizer") else frozenset()
        self._info = None

    # ------------------------------------------------------------------ info --
    @property
    def info(self):
        if self._info is None:
            def meta(name):
                obj = _read_json(os.path.join(self.models_dir, name), {}) or {}
                return obj.get("meta", {})
            report = _read_json(os.path.join(self.models_dir, "eval_report.json"), {}) or {}
            core_rep = _read_json(os.path.join(self.models_dir, "core_report.json"), {}) or {}
            clf_meta = (self.clf or {}).get("meta", {})
            test = report.get("test", {})
            self._info = {
                "version": VERSION,
                "labels": list(LABELS),
                "bloom": self.bloom,
                "models": {
                    "tagger": _pick_metrics(meta("tagger.json"), core_rep.get("tagger", {})),
                    "parser": _pick_metrics(meta("depparse.json"), core_rep.get("parser", {})),
                    "lemmatizer": _pick_metrics(meta("lemma.json"), core_rep.get("lemmatizer", {})),
                    "classifier": {
                        "accuracy": test.get("accuracy"),
                        "macro_f1": test.get("macro_f1"),
                        "challenge_accuracy": (report.get("challenge") or {}).get("accuracy"),
                        "cv_accuracy": clf_meta.get("cv_accuracy"),
                        "cv_macro_f1": clf_meta.get("cv_macro_f1"),
                        "C": clf_meta.get("C"),
                        "n_features": len(self.clf["vocab"]) if self.clf else 0,
                        "n_train": clf_meta.get("n_train"),
                        "n_test": test.get("n"),
                    },
                    "grammar": {"rules": self.cfg.grammar.visible_rules,
                                "nonterminals": self.cfg.grammar.visible_nonterminals},
                },
                "built_at": clf_meta.get("created"),
            }
        return self._info

    # ------------------------------------------------------------ preprocess --
    def _core(self, text, cache=True):
        hit = self._core_cache.get(text) if cache else None
        if hit is not None:
            self._core_cache.move_to_end(text)
            return hit, {"tokenize": 0.0, "lemmatize": 0.0, "tag": 0.0, "parse": 0.0}, True
        out = self.core.process(text)
        if isinstance(out, dict):
            tokens = out["tokens"]
            timings = dict(out.get("timings", {}))
        else:
            tokens = out
            timings = {}
        for k in ("tokenize", "lemmatize", "tag", "parse"):
            timings.setdefault(k, 0.0)
        self._core_cache[text] = tokens
        if len(self._core_cache) > CORE_CACHE_SIZE:
            self._core_cache.popitem(last=False)
        return tokens, timings, False

    def preprocess(self, text, cache=False):
        """Tokens, parse, chunks, concepts and CFG parse (no classification).
        `cache=True` reuses core results for repeated texts (bulk training / coverage)."""
        t0 = _now()
        tokens, timings, _ = self._core(text, cache)
        t1 = _now()
        cfg = self.cfg.parse(tokens)
        t2 = _now()
        root = -1
        for t in tokens:
            if t["head"] == -1:
                root = t["i"]
                break
        chunks = noun_chunks(tokens)
        concepts = extract_concepts(tokens, chunks, self.generic_nouns,
                                    instruction_words=self.instruction_words, stopwords=self.stopwords)
        timings = {
            "tokenize": timings["tokenize"], "lemmatize": timings["lemmatize"],
            "tag": timings["tag"], "parse": timings["parse"],
            "core_total": t1 - t0, "cfg": t2 - t1,
        }
        return {"text": text, "tokens": tokens, "root": root, "chunks": chunks,
                "concepts": concepts, "cfg": cfg, "timings": timings}

    def features_for(self, pre, groups=None):
        return extract_features(pre["tokens"], pre["cfg"], self.lexicon, groups or self.groups)

    # --------------------------------------------------------------- analyze --
    def _classify(self, feats):
        probs = self.model.predict_proba(feats)
        return probs

    def analyze(self, text, _split=True, cache=False):
        t_start = _now()
        pre = self.preprocess(text, cache)
        t0 = _now()
        feats = self.features_for(pre)
        t1 = _now()
        probs = self._classify(feats)
        ml = argmax(probs)
        order = sorted(range(len(LABELS)), key=lambda k: (-probs[k], k))
        margin = probs[order[0]] - probs[order[1]]
        ml_label = LABELS[ml]
        cfg_label = pre["cfg"]["category"] if pre["cfg"]["matched"] else None
        t2 = _now()

        label = ml_label
        decided_by = "ml"
        ambiguous = margin < self.margin_threshold
        if ambiguous and cfg_label is not None and self.decision.get("cfg_when_ambiguous"):
            label = cfg_label
            decided_by = "cfg"

        # multi-intent clauses
        clauses = []
        spans = split_clauses(pre["tokens"]) if _split else []
        toks = pre["tokens"]
        if len(spans) >= 2:
            for (a, b) in spans:
                cs = toks[a]["start"]
                ce = toks[b - 1]["end"]
                sub = self.analyze(text[cs:ce], _split=False, cache=cache)
                clauses.append({"text": text[cs:ce], "start": cs, "end": ce,
                                "label": sub["prediction"]["label"],
                                "probs": sub["prediction"]["probs"]})
            labs = [c["label"] for c in clauses]
            if len(set(labs)) > 1 and self.decision.get("rule6", True):
                best = labs[0]
                for lab in labs[1:]:
                    if BLOOM_RANK[lab] > BLOOM_RANK[best]:
                        best = lab
                if best != label:
                    label = best
                    decided_by = "rule6"
        else:
            s = toks[0]["start"] if toks else 0
            e = toks[-1]["end"] if toks else 0
            clauses.append({"text": text[s:e], "start": s, "end": e, "label": ml_label,
                            "probs": dict(zip(LABELS, probs))})
        t3 = _now()

        li = LABELS.index(label)
        expl = self.model.contributions(feats, li, k=10)
        prediction = {
            "label": label,
            "probs": dict(zip(LABELS, probs)),
            "confidence": probs[li],
            "margin": margin,
            "ambiguous": ambiguous,
            "threshold": self.margin_threshold,
            "explanation": expl,
            "sources": {"ml": ml_label, "cfg": cfg_label,
                        "agreement": (cfg_label == ml_label) if cfg_label is not None else None,
                        "decided_by": decided_by},
        }
        tm = pre["timings"]
        timings = {
            "tokenize": tm["tokenize"], "lemmatize": tm["lemmatize"], "tag": tm["tag"],
            "parse": tm["parse"], "cfg": tm["cfg"], "features": t1 - t0,
            "classify": (t2 - t1), "clauses": t3 - t2, "total": _now() - t_start,
        }
        return {
            "text": text,
            "tokens": pre["tokens"],
            "root": pre["root"],
            "chunks": pre["chunks"],
            "concepts": pre["concepts"],
            "cfg": pre["cfg"],
            "features": feats,
            "prediction": prediction,
            "clauses": clauses,
            "bloom": self.bloom.get(label, {}),
            "timings": timings,
        }

    def analyze_many(self, texts, cache=False):
        return [self.analyze(t, cache=cache) for t in texts]

    # ----------------------------------------------------------------- paper --
    def segment_paper(self, raw):
        return segment_paper(raw)

    def audit_paper(self, raw, target_mix=None):
        return _audit.audit_paper(self, raw, target_mix)

    # ------------------------------------------------------------- transform --
    def transform(self, text, target):
        return _transform.transform(self, text, target)

    def blueprint(self, text):
        return _blueprint.blueprint(self, text)

    # ----------------------------------------------------------------- learn --
    def learn(self, text, label, max_steps=10):
        if label not in LABELS:
            raise ValueError("unknown label %r" % label)
        pre = self.preprocess(text)
        feats = self.features_for(pre)
        target = LABELS.index(label)
        before = self.model.predict_proba(feats)
        probs = before
        steps = 0
        while steps < max_steps and argmax(probs) != target:
            self.model.sgd_step(feats, target)
            steps += 1
            probs = self.model.predict_proba(feats)
        return {"before": dict(zip(LABELS, before)), "after": dict(zip(LABELS, probs)),
                "updates": steps, "label": label,
                "predicted_before": LABELS[argmax(before)], "predicted_after": LABELS[argmax(probs)],
                "total_updates": self.model.learned}

    def reset_learning(self):
        self.model.reset()
        return {"ok": True}

    # --------------------------------------------------------------- grammar --
    def grammar_coverage(self, items):
        by = {lab: {"total": 0, "covered": 0, "correct": 0} for lab in LABELS}
        conflicts = []
        covered = 0
        correct = 0
        for it in items:
            tokens, _, _ = self._core(it["text"])
            r = self.cfg.parse(tokens)
            gold = it.get("label")
            if gold in by:
                by[gold]["total"] += 1
            cat = r["category"] if r["matched"] else None
            if cat is None:
                continue
            covered += 1
            if gold in by:
                by[gold]["covered"] += 1
            if cat == gold:
                correct += 1
                if gold in by:
                    by[gold]["correct"] += 1
            elif gold is not None:
                conflicts.append({"text": it["text"], "gold": gold, "cfg": cat, "rule": r["rule"]})
        n = len(items)
        return {"covered": covered, "total": n, "coverage": covered / n if n else 0.0,
                "correct": correct, "precision": correct / covered if covered else 0.0,
                "by_label": by, "conflicts": conflicts}

    # -------------------------------------------------------------- evaluate --
    def evaluate(self, items):
        gold, pred, errors = [], [], []
        for it in items:
            a = self.analyze(it["text"], cache=True)
            p = a["prediction"]["label"]
            gold.append(it["label"])
            pred.append(p)
            if p != it["label"]:
                errors.append({"text": it["text"], "gold": it["label"], "pred": p,
                               "probs": a["prediction"]["probs"]})
        m = metrics(gold, pred)
        m["errors"] = errors
        m["labels"] = list(LABELS)
        return m

    def datasets(self):
        out = {}
        for name in ("train", "test"):
            path = os.path.join(REPO, "data", name + ".jsonl")
            rows = []
            if os.path.exists(path):
                with open(path, encoding="utf-8") as fh:
                    for line in fh:
                        line = line.strip()
                        if line:
                            rows.append(json.loads(line))
            out[name] = rows
        return out

    # ---------------------------------------------------------------- helpers --
    def lemma_vector_terms(self, tokens):
        """Content lemmas used for TF-IDF similarity."""
        return [norm_lemma(t) for t in content_tokens(tokens)]


def _pick_metrics(meta, report):
    """Scalar metrics and nested metric groups (lists such as training histories dropped)."""
    def strip(d):
        return {k: (strip(v) if isinstance(v, dict) else v) for k, v in d.items()
                if isinstance(v, (int, float, str, dict))}
    out = {}
    for src in (report, meta):
        if isinstance(src, dict):
            for k, v in strip(src).items():
                out.setdefault(k, v)
    return out
