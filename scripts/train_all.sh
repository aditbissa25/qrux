#!/usr/bin/env bash
# Rebuild every model from raw data, in dependency order.
#   bash scripts/train_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/ud logs
UD=https://raw.githubusercontent.com/UniversalDependencies
for split in train dev test; do
  [ -f data/ud/en_ewt-ud-$split.conllu ] || curl -sSfL "$UD/UD_English-EWT/master/en_ewt-ud-$split.conllu" -o data/ud/en_ewt-ud-$split.conllu
  [ -f data/ud/en_gum-ud-$split.conllu ] || curl -sSfL "$UD/UD_English-GUM/master/en_gum-ud-$split.conllu" -o data/ud/en_gum-ud-$split.conllu
done
python scripts/train_lemmatizer.py               # models/lemma.json
python scripts/train_tagger.py --jackknife 4     # jack-knifed tags for parser training
python scripts/train_tagger.py                   # models/tagger.json
python scripts/train_parser.py --epochs 8        # models/depparse.json
python scripts/eval_tokenizer.py                 # tokenizer F1 -> models/core_report.json
cp qrux_nlp/grammar/question.cfg models/grammar.cfg
python scripts/train_classifier.py               # models/classifier.json, models/templates.json
python scripts/evaluate.py                       # models/eval_report.json, docs/figures/
python -m pytest -q tests
