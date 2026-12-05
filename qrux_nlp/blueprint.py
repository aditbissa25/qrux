"""Answer blueprint: an answer scaffold for the predicted category.

Section skeletons come from models/templates.json ("blueprints"); data-driven parts
are mined from the training corpus at export time:
  * comparison aspects ("in terms of ...", "Compare the <aspect> of X and Y") per subject,
  * related terms (concepts co-occurring with the question's concepts),
  * suggested marks: the marks policy per Bloom level stored in templates.json.
"""
from __future__ import annotations

from .transform import detect_domain, partner_for, surface_form


def _fmt(s, slots):
    out = s
    for k, v in slots.items():
        out = out.replace("{" + k + "}", v)
    return out


def related_terms(engine, concepts, k=5):
    rel = engine.templates.get("related", {})
    scores = {}
    order = []
    for c in concepts:
        for other, cnt in rel.get(c, []):
            o = other.lower()
            if o in concepts:
                continue
            if o not in scores:
                scores[o] = 0
                order.append(other)
            scores[o] += cnt
    order.sort(key=lambda x: (-scores[x.lower()], x.lower()))
    return order[:k]


def aspects_for(engine, domain, k=5):
    asp = engine.templates.get("aspects", {})
    out = []
    if domain:
        for a, _c in asp.get(domain["subject"], []):
            if a not in out:
                out.append(a)
    for a, _c in asp.get("_global", []):
        if a not in out:
            out.append(a)
    return out[:k]


def blueprint(engine, text):
    a = engine.analyze(text)
    label = a["prediction"]["label"]
    concepts = list(a["concepts"])
    c1 = surface_form(text, concepts[0]) if concepts else "the concept"
    c2 = surface_form(text, concepts[1]) if len(concepts) > 1 else None
    domain = detect_domain(engine, a["tokens"])
    if label == "comparison" and c2 is None and concepts:
        c2 = partner_for(engine, concepts[0], set(concepts), domain)
    if c2 is None:
        c2 = "the alternative"
    slots = {"C1": c1, "C2": c2, "DOMAIN": domain["name"] if domain else "the subject"}
    spec = engine.templates.get("blueprints", {}).get(label, [])
    sections = []
    for sec in spec:
        item = {"title": _fmt(sec["title"], slots), "guidance": _fmt(sec["guidance"], slots),
                "slot": _fmt(sec["slot"], slots)}
        kind = sec.get("kind")
        if kind == "aspects":
            asp = aspects_for(engine, domain)
            item["items"] = asp
            item["table"] = {"columns": ["Aspect", c1, c2], "rows": [[x, "", ""] for x in asp]}
        elif kind == "related":
            item["items"] = related_terms(engine, concepts)
        sections.append(item)
    bloom = a["bloom"]
    marks_policy = engine.templates.get("marks", {})
    lvl = str(bloom.get("level"))
    base = marks_policy.get("by_level", {}).get(lvl)
    extra = marks_policy.get("per_extra_clause", 0)
    suggested = None
    if base is not None:
        suggested = base + extra * max(0, len(a["clauses"]) - 1)
    return {
        "text": text,
        "label": label,
        "probs": a["prediction"]["probs"],
        "concepts": concepts,
        "domain": domain,
        "sections": sections,
        "suggested_marks": suggested,
        "marks_policy": marks_policy.get("description"),
        "bloom": bloom,
    }
