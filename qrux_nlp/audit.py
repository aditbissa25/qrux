"""Question-paper audit: label mix vs. target, balance score, and issues detected
from the analyses."""
from __future__ import annotations

import math

from .classifier import LABELS
from .features import norm_lemma
from .syntax import content_tokens

DUPLICATE_COSINE = 0.8
VAGUE_MAX_CONTENT = 3


def jensen_shannon(p, q):
    """JSD in bits (0 = identical, 1 = disjoint) between two label distributions."""
    jsd = 0.0
    for lab in LABELS:
        a = p.get(lab, 0.0)
        b = q.get(lab, 0.0)
        m = 0.5 * (a + b)
        if a > 0:
            jsd += 0.5 * a * math.log2(a / m)
        if b > 0:
            jsd += 0.5 * b * math.log2(b / m)
    return max(0.0, jsd)


def normalize_mix(mix):
    tot = 0.0
    for lab in LABELS:
        tot += max(0.0, float(mix.get(lab, 0.0)))
    if tot <= 0:
        return {lab: 1.0 / len(LABELS) for lab in LABELS}
    return {lab: max(0.0, float(mix.get(lab, 0.0))) / tot for lab in LABELS}


def tfidf_vectors(engine, analyses):
    """Lemma TF-IDF vectors; document frequencies = train corpus + this paper."""
    docs = []
    for a in analyses:
        terms = [norm_lemma(t) for t in content_tokens(a["tokens"])]
        tf = {}
        for w in terms:
            tf[w] = tf.get(w, 0) + 1
        docs.append(tf)
    df_paper = {}
    for tf in docs:
        for w in tf:
            df_paper[w] = df_paper.get(w, 0) + 1
    n_train = engine.idf.get("n_docs", 0)
    df_train = engine.idf.get("df", {})
    n = n_train + len(docs)
    vecs = []
    for tf in docs:
        v = {}
        norm = 0.0
        for w, c in tf.items():
            df = df_train.get(w, 0) + df_paper[w]
            x = c * (math.log((n + 1.0) / (df + 1.0)) + 1.0)
            v[w] = x
            norm += x * x
        vecs.append((v, math.sqrt(norm)))
    return vecs


def cosine(a, b):
    va, na = a
    vb, nb = b
    if na == 0 or nb == 0:
        return 0.0
    if len(vb) < len(va):
        va, vb = vb, va
    dot = 0.0
    for w, x in va.items():
        y = vb.get(w)
        if y is not None:
            dot += x * y
    return dot / (na * nb)


def audit_paper(engine, raw, target_mix=None):
    segs = engine.segment_paper(raw)
    items = []
    for s in segs:
        a = engine.analyze(s["text"])
        it = dict(s)
        it["analysis"] = a
        items.append(it)
    n = len(items)
    counts = {lab: 0 for lab in LABELS}
    for it in items:
        counts[it["analysis"]["prediction"]["label"]] += 1
    mix = {lab: (counts[lab] / n if n else 0.0) for lab in LABELS}
    if target_mix:
        target = normalize_mix(target_mix)
        target_source = "user"
    else:
        target = normalize_mix(engine.clf.get("label_distribution", {}))
        target_source = "train distribution"
    jsd = jensen_shannon(mix, target) if n else 1.0
    score = int(math.floor(100.0 * (1.0 - jsd) + 0.5))

    issues = []
    analyses = [it["analysis"] for it in items]
    vecs = tfidf_vectors(engine, analyses)
    for j in range(n):
        for i in range(j):
            sim = cosine(vecs[i], vecs[j])
            if sim >= DUPLICATE_COSINE:
                issues.append({
                    "index": j, "type": "duplicate", "other": i, "similarity": sim,
                    "message": "Q%s is a near-duplicate of Q%s (lemma TF-IDF cosine %.2f)"
                               % (items[j]["number"], items[i]["number"], sim),
                })
                break
    for k, it in enumerate(items):
        a = it["analysis"]
        num = it["number"]
        labs = []
        for c in a["clauses"]:
            if c["label"] not in labs:
                labs.append(c["label"])
        if len(a["clauses"]) >= 2 and len(labs) >= 2:
            issues.append({"index": k, "type": "double_barreled",
                           "message": "Q%s asks %d things at once (%s); consider splitting it"
                                      % (num, len(a["clauses"]), " + ".join(labs))})
        p = a["prediction"]
        if p["ambiguous"]:
            order = sorted(LABELS, key=lambda lab: (-p["probs"][lab], LABELS.index(lab)))
            issues.append({"index": k, "type": "ambiguous",
                           "message": "Q%s is ambiguous between %s (%.0f%%) and %s (%.0f%%); margin %.2f < %.2f"
                                      % (num, order[0], 100 * p["probs"][order[0]], order[1],
                                         100 * p["probs"][order[1]], p["margin"], engine.margin_threshold)})
        instr = engine.instruction_words
        has_task = a["cfg"]["matched"] or any(t["text"].lower() in instr or t["xpos"] in ("WP", "WDT", "WRB")
                                              for t in a["tokens"])
        ncont = len([t for t in content_tokens(a["tokens"]) if t["text"].lower() not in instr])
        if ncont <= VAGUE_MAX_CONTENT and not has_task:
            issues.append({"index": k, "type": "vague",
                           "message": "Q%s is very short (%d content word%s) and states no task; it may be too vague"
                                      % (num, ncont, "" if ncont == 1 else "s")})
        if not has_task and not any(t["upos"] in ("VERB", "AUX") for t in a["tokens"]):
            issues.append({"index": k, "type": "missing_verb",
                           "message": "Q%s has no verb; state the task explicitly (e.g. define / explain / compare)" % num})
    issues.sort(key=lambda x: (x["index"], x["type"]))

    suggestions = []
    for lab in LABELS:
        want = target[lab] * n
        diff = want - counts[lab]
        if diff >= 1.0:
            suggestions.append({"label": lab, "add": int(math.floor(diff + 0.5)),
                                "message": "add %d %s question%s" % (int(math.floor(diff + 0.5)), lab,
                                                                    "" if int(math.floor(diff + 0.5)) == 1 else "s")})
        elif diff <= -1.0:
            suggestions.append({"label": lab, "remove": int(math.floor(-diff + 0.5)),
                                "message": "%d fewer %s question%s" % (int(math.floor(-diff + 0.5)), lab,
                                                                      "" if int(math.floor(-diff + 0.5)) == 1 else "s")})
    bloom_mix = {}
    for it in items:
        b = it["analysis"]["bloom"]
        key = "L%s %s" % (b.get("level"), b.get("name"))
        bloom_mix[key] = bloom_mix.get(key, 0) + 1
    return {
        "items": items,
        "counts": counts,
        "mix": mix,
        "target": target,
        "target_source": target_source,
        "balance": {"jsd": jsd, "score0to100": score},
        "issues": issues,
        "suggestions": suggestions,
        "bloom_mix": bloom_mix,
    }
