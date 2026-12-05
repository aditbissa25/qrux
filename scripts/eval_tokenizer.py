"""Tokenizer F1 against the gold tokenization of UD English EWT/GUM test (surface tokens,
multi-word tokens kept whole as they appear in the text); adds it to models/core_report.json."""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from qrux_nlp.tokenizer import tokenize_spans  # noqa: E402


def gold_spans(path):
    sents, text, forms, skip_to = [], None, [], 0
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if line.startswith("# text = "):
            text = line[9:]
        elif not line:
            if text is not None:
                spans, pos, ok = [], 0, True
                for f in forms:
                    k = text.find(f, pos)
                    if k < 0:
                        ok = False
                        break
                    spans.append((k, k + len(f)))
                    pos = k + len(f)
                if ok:
                    sents.append((text, spans))
            text, forms, skip_to = None, [], 0
        elif not line.startswith("#"):
            cols = line.split("\t")
            tid = cols[0]
            if "." in tid:
                continue
            if "-" in tid:
                a, b = tid.split("-")
                skip_to = int(b)
                forms.append(cols[1])
                continue
            if skip_to and int(tid) <= skip_to:
                continue
            forms.append(cols[1])
    return sents


def main():
    out = {}
    tp = fp = fn = 0
    for bank in ("en_ewt-ud-test.conllu", "en_gum-ud-test.conllu"):
        t_, p_, g_ = 0, 0, 0
        for text, gold in gold_spans(os.path.join(ROOT, "data", "ud", bank)):
            pred = set(tokenize_spans(text))
            g = set(gold)
            t_ += len(pred & g); p_ += len(pred); g_ += len(g)
        prec, rec = t_ / p_, t_ / g_
        out[bank.split("-")[0]] = {"precision": round(prec, 6), "recall": round(rec, 6), "f1": round(2 * prec * rec / (prec + rec), 6)}
        tp += t_; fp += p_ - t_; fn += g_ - t_
    prec, rec = tp / (tp + fp), tp / (tp + fn)
    out["f1"] = round(2 * prec * rec / (prec + rec), 6)
    rep_path = os.path.join(ROOT, "models", "core_report.json")
    rep = json.load(open(rep_path))
    rep["tokenizer"] = out
    json.dump(rep, open(rep_path, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
