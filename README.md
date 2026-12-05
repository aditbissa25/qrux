# Qrux: Automated Educational Question Classification

Qrux reads an exam question and decides which cognitive operation it asks for: **definition**, **explanation**, **comparison** or **application** (Bloom's levels Remember, Understand, Apply, Analyze). It then shows the linguistic evidence behind the decision. Every NLP component is implemented from scratch in Python, including the POS tagger, the dependency parser and the question grammar.

> NLP Project-Based Learning · Natural Language Processing (23AD72) · Department of Artificial Intelligence and Data Science, Ramaiah Institute of Technology · Problem #11 · SDG 4 Quality Education
> Team: Adit Bissa (1MS23AD006), Prajyot Kotekar (1MS23AD043), Varadaraj Borkar (1MS23AD062) · Supervised by Dr. Vaneeta M

## Results (held-out test set, 440 questions)

| Model | Accuracy | Macro-F1 |
| --- | --- | --- |
| majority class | 25.0% | 0.100 |
| first-word keyword rules | 52.3% | 0.498 |
| CFG frames only (else majority) | 82.3% | 0.830 |
| TF-IDF + Naive Bayes | 87.7% | 0.878 |
| TF-IDF + logistic regression | 89.5% | 0.896 |
| Qrux (full model) | 93.6% | 0.936 |

On the 112 adversarial "challenge" questions, where surface cues mislead, accuracy is **85.7%**. Predictions above the learned confidence margin are 97.2% correct (399 questions). The 41 flagged as ambiguous are 58.5% correct.

| Category | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Definition | 0.905 | 0.955 | 0.929 | 110 |
| Explanation | 0.945 | 0.945 | 0.945 | 110 |
| Comparison | 0.962 | 0.927 | 0.944 | 110 |
| Application | 0.935 | 0.918 | 0.927 | 110 |

Feature-group ablation (cumulative):

| Feature groups | Accuracy | Macro-F1 |
| --- | --- | --- |
| bow | 90.9% | 0.909 |
| bow + lemma | 92.7% | 0.927 |
| bow + lemma + pos | 92.0% | 0.921 |
| bow + lemma + pos + dep | 92.7% | 0.928 |
| bow + lemma + pos + dep + cfg | 94.1% | 0.941 |
| bow + lemma + pos + dep + cfg + cue | 93.6% | 0.936 |

Core NLP components on UD English-EWT test: POS tagging 95.0% (UPOS) / 94.3% (XPOS); dependency parsing 85.4% UAS / 82.5% LAS with predicted tags; lemmatization 97.9%.

All numbers come from `models/eval_report.json` and `models/core_report.json`, produced by `scripts/evaluate.py` and the training scripts.

## How it works

![Architecture](docs/figures/architecture.png)

1. **Tokenizer** (`qrux_nlp/tokenizer.py`): rule-based UD/Penn tokenization with character offsets. It handles clitics, abbreviations, numbers with units and marks annotations.
2. **POS tagger** (`tagger.py`): a greedy averaged perceptron over word, affix, shape and context features, predicting joint UPOS|XPOS tags. Trained on UD English EWT + GUM (23,858 sentences).
3. **Lemmatizer** (`lemmatizer.py`): an exception table plus suffix-rewrite rules learned per part of speech from the treebank's gold lemmas.
4. **Dependency parser** (`depparse.py`): a labelled arc-hybrid transition system with an averaged perceptron and a dynamic oracle, trained with jack-knifed POS tags.
5. **Question grammar** (`grammar/question.cfg`, `earley.py`): a context-free grammar of question frames (137 productions), parsed with an Earley chart parser. It can be edited live in the Grammar studio.
6. **Features** (`features.py`): word and lemma n-grams, wh-word, modals, numbers, POS bigrams, the root verb and its dependents, NP coordination, the CFG frame, and a cue lexicon learned with the log-odds ratio with an informative Dirichlet prior.
7. **Classifier** (`classifier.py`): multinomial logistic regression with L2 regularisation, trained by L-BFGS with C chosen by stratified 5-fold cross-validation. It also learns an ambiguity threshold and splits compound questions into clauses.

![Workflow](docs/figures/workflow.png)

## Features of the web app

| View | What it does |
| --- | --- |
| Lens | Live analysis of one question: tokens, lemmas and POS tags, an interactive dependency-arc diagram, the CFG parse tree, probabilities and the features that drove the decision |
| Shift | Rewrites a question toward another category with templates mined from the corpus; the classifier must verify each rewrite |
| Blueprint | An answer scaffold for the question type, with concepts, comparison aspects and suggested marks |
| Paper audit | Paste or upload a whole paper (.txt/.docx/.pdf) to get each question classified, the cognitive mix against a target blueprint (balance from Jensen–Shannon divergence), and issues such as duplicates, double-barrelled, ambiguous and vague questions |
| Teach | Correct a label and watch an online gradient step move the probabilities, then re-score the test set |
| Grammar studio | Edit the CFG, recompile it live, and see coverage and precision on both datasets |
| Model lab | Confusion matrix (click a cell to see its questions), per-class scores, ablation and baselines, plus a live re-evaluation |
| Corpus | Browse and filter the 1,868 labelled questions, with corpus statistics |
| How it works | One question followed through every stage, with real intermediate outputs and timings |

## Run it

```bash
python3 -m pip install -r requirements.txt
python3 cli.py --demo                       # terminal walkthrough of every stage
python3 cli.py "Explain the difference between RAM and ROM."
python3 cli.py --eval                       # re-run the held-out evaluation
python3 cli.py --paper examples/sample_paper.txt   # audit a question paper

cd web && npm install && npm run build && cd ..
python3 server.py                           # web app + API on http://127.0.0.1:5000
```

Deployment (Vercel), development mode and full retraining are covered in [docs/deploy.md](docs/deploy.md). Tests: `python3 -m pytest -q`.

## Repository layout

```
qrux_nlp/        NLP engine (tokenizer, tagger, lemmatizer, parser, CFG, features, classifier, pipeline)
models/          trained models and evaluation reports (JSON)
data/            train.jsonl, test.jsonl, annotation guidelines, leakage report
scripts/         training and evaluation scripts
cli.py           command-line interface
server.py        Flask API (+ serves the built web app)
api/index.py     Vercel serverless entry point
web/             React front end (UI only; all NLP runs in Python)
tests/           pytest suite
docs/            figures, diagrams, deployment notes, design research
```

## Data

The 1,868 questions span 58 subjects. They were written for this project following [data/annotation_guidelines.md](data/annotation_guidelines.md). The 440 test questions were written separately from the 1,428 training questions. A leakage check (`scripts/leakage_check.py`) confirms that no test question has a token-set Jaccard similarity of 0.7 or more with any training question. The POS tagger, lemmatizer and parser are trained on the Universal Dependencies English EWT and GUM treebanks (CC BY-SA 4.0).
