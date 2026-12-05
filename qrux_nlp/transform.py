"""Rewrite a question into another cognitive category.

1. concepts are extracted from the dependency parse (noun chunks in argument slots);
2. target-category templates mined from the training corpus (models/templates.json,
   built by scripts/train_classifier.py) are filled with them;
3. for comparison, a second concept is taken from the question itself or, if it has
   only one, from the comparison co-occurrence table mined from the training corpus;
4. every candidate is run back through the classifier: verified = (predicted == target).

"""
from __future__ import annotations

from .classifier import LABELS
from .features import norm_lemma
from .syntax import content_tokens


def surface_form(text, concept):
    """Original-case spelling of a (lower-cased) concept inside `text`."""
    k = text.lower().find(concept)
    if k < 0:
        return concept
    return text[k:k + len(concept)]


def detect_domain(engine, tokens):
    """Subject whose mined keyword set overlaps most with the question lemmas."""
    subjects = engine.templates.get("subjects", {})
    lem = set(norm_lemma(t) for t in content_tokens(tokens))
    best = None
    best_score = 0.0
    for name in sorted(subjects):
        kw = subjects[name]["keywords"]
        score = 0.0
        for w, weight in kw:
            if w in lem:
                score += weight
        if score > best_score:
            best = name
            best_score = score
    if best is None:
        return None
    return {"subject": best, "name": subjects[best]["name"], "score": best_score}


def partner_for(engine, concept, exclude):
    """Most frequent comparison partner of `concept` in the training corpus."""
    cooc = engine.templates.get("cooc", {})
    heads = engine.templates.get("cooc_head", {})
    cands = cooc.get(concept)
    if not cands:
        words = concept.split(" ")
        cands = heads.get(words[-1]) if words else None
    if not cands:
        return None
    for other, _count in cands:
        if other.lower() != concept and other.lower() not in exclude:
            return other
    return None


def fill(template, slots):
    out = template
    for key, val in slots.items():
        out = out.replace("{" + key + "}", val)
    if out and out[0].isalpha():
        out = out[0].upper() + out[1:]
    return out


def transform(engine, text, target, max_candidates=12):
    if target not in LABELS:
        raise ValueError("unknown target label %r" % target)
    src = engine.analyze(text)
    concepts = list(src["concepts"])
    c1 = surface_form(text, concepts[0]) if concepts else None
    c2 = surface_form(text, concepts[1]) if len(concepts) > 1 else None
    partner_source = "question" if c2 else None
    if target == "comparison" and c1 and not c2:
        c2 = partner_for(engine, concepts[0], set(concepts))
        partner_source = "corpus co-occurrence" if c2 else None
    domain = detect_domain(engine, src["tokens"])
    slots = {}
    if c1:
        slots["C1"] = c1
    if c2:
        slots["C2"] = c2
    if domain:
        slots["DOMAIN"] = domain["name"]
    cands = []
    seen = set()
    for tpl in engine.templates.get("templates", {}).get(target, []):
        need = tpl["slots"]
        if any(s not in slots for s in need):
            continue
        q = fill(tpl["t"], slots)
        key = q.lower()
        if key in seen:
            continue
        seen.add(key)
        cands.append((q, tpl))
        if len(cands) >= max_candidates:
            break
    out = []
    for q, tpl in cands:
        a = engine.analyze(q)
        p = a["prediction"]
        out.append({"question": q, "predicted": p["label"], "probs": p["probs"],
                    "verified": p["label"] == target, "template": tpl["t"],
                    "support": tpl.get("count", 0), "source": tpl.get("source", "corpus")})
    out.sort(key=lambda c: (0 if c["verified"] else 1, -c["probs"][target], c["question"]))
    return {
        "source": text,
        "source_label": src["prediction"]["label"],
        "target": target,
        "concepts": concepts,
        "slots": slots,
        "partner_source": partner_source,
        "domain": domain,
        "candidates": out,
    }
