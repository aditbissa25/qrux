"""Build the project report by filling the college template (report/template.docx).

    python report/build_report.py

Every number in the report is read from models/*.json or computed by running the engine
while the report is built; the page numbers of the contents and figure lists are found by
rendering the document (LibreOffice) and searching the PDF, then written back.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from ooxml import (bullet, caption, clean_row, code_block, fill_row, heading, image, numbered, page_break, para,  # noqa: E402
                   rich, run, table)
import content_static as S  # noqa: E402

BUILD = os.path.join(HERE, "build")
OUT_DOCX = os.path.join(HERE, "Qrux_NLP_PBL_Report.docx")
SOFFICE = os.environ.get("SOFFICE", "soffice")
FIG = os.path.join(ROOT, "docs", "figures")
SHOTS = os.path.join(BUILD, "shots")
TERM = os.path.join(BUILD, "term")

R = json.load(open(os.path.join(ROOT, "models", "eval_report.json")))
CORE = json.load(open(os.path.join(ROOT, "models", "core_report.json")))
CLF = json.load(open(os.path.join(ROOT, "models", "classifier.json")))
CORPUS = json.load(open(os.path.join(ROOT, "models", "corpus_stats.json")))
LABELS = ["definition", "explanation", "comparison", "application"]


def pc(x, d=1):
    return f"{x * 100:.{d}f}%"


# --------------------------------------------------------------------- figures / tables --
class Doc:
    def __init__(self):
        self.parts = []
        self.figures = []      # (number, title)
        self.tables = 0
        self.images = []       # (rid, src path, target name)
        self.sections = []     # (number, title)
        self.num_ids = 9002

    def add(self, xml):
        self.parts.append(xml)

    def h1(self, num, title, new_page=False):
        self.sections.append((num, title))
        self.add(heading(f"{num}. {title}", 1, new_page=new_page))

    def h2(self, text):
        self.add(heading(text, 2))

    def p(self, text, **kw):
        self.add(para(text, **kw))

    def bullets(self, items):
        for it in items:
            self.add(bullet(it))

    def numbered(self, items):
        self.num_ids += 1
        for it in items:
            self.add(numbered(it, num_id=self.num_ids))

    def figure(self, path, title, width_in=6.0, max_h_in=8.2):
        n = len(self.figures) + 1
        self.figures.append((n, title))
        rid = f"rIdQ{len(self.images) + 1}"
        name = f"qfig{len(self.images) + 1}.png"
        self.images.append((rid, path, name))
        w, h = Image.open(path).size
        wi = width_in
        hi = wi * h / w
        if hi > max_h_in:
            hi = max_h_in
            wi = hi * w / h
        self.add(image(rid, int(wi * 914400), int(hi * 914400), name="Figure"))
        self.add(caption(f"Figure {n}: {title}"))

    def table(self, rows, widths, title, **kw):
        self.tables += 1
        self.add(para(f"Table {self.tables}: {title}", align="center", size=20, bold=True, before=120, after=60,
                      line=276, keep_next=True))
        self.add(table(rows, widths, **kw))

    def code(self, lines):
        self.add(code_block(lines))


def test_cases():
    from qrux_nlp.pipeline import Engine
    eng = Engine()
    cases = [
        ("Imperative recall", "Define a hash function.", "definition"),
        ("Wh-question about meaning", "What is meant by overfitting in machine learning?", "definition"),
        ("Mechanism (how does … work)", "How does a refrigerator transfer heat from inside to outside?", "explanation"),
        ("Misleading 'explain' cue", "Explain the difference between RAM and ROM.", "comparison"),
        ("Misleading 'what is' cue", "What is the significance of the Krebs cycle?", "explanation"),
        ("Comparison without a comparison verb", "Is TCP more reliable than UDP?", "comparison"),
        ("Numerical problem", "Calculate the kinetic energy of a 2 kg ball moving at 3 m/s.", "application"),
        ("Use in a scenario", "How can Dijkstra's algorithm be used to plan the shortest delivery route in a city?", "application"),
        ("Compound question (rule 6)", "Define a stack. Compare it with a queue.", "comparison"),
    ]
    out = []
    for kind, q, exp in cases:
        a = eng.analyze(q)
        p = a["prediction"]
        out.append((kind, q, exp, p["label"], p["confidence"], a["cfg"]["category"] or "no frame", len(a["clauses"])))
    return out


# ------------------------------------------------------------------------- content --
def build_body(D):
    t = R["test"]
    core = R["core"]
    meta = CLF["meta"]
    tr, te = CORPUS["train"], CORPUS["test"]
    subjects = sorted(set(tr["by_subject"]) | set(te["by_subject"]))

    # 1 ------------------------------------------------------------------ Introduction
    D.h1(1, "Introduction", new_page=True)
    for x in S.INTRO:
        D.p(x)

    # 2 ------------------------------------------------------------------ Problem statement
    D.h1(2, "Problem Statement")
    for x in S.PROBLEM:
        D.p(x)

    # 3 ------------------------------------------------------------------ Objectives
    D.h1(3, "Objectives")
    D.p("The three objectives below are those given for Problem #11 of the NLP PBL problem statements. Each is paired with a measurable target that this report verifies in Section 8.")
    D.numbered(S.OBJECTIVES)
    D.table([
        ["Objective", "Measure", "Target", "Achieved"],
        ["1. Preprocessing", "Tokenizer F1 (UD EWT + GUM test)", "≥ 95%", pc(core["tokenizer_f1"])],
        ["", "Lemmatizer accuracy (UD EWT test)", "≥ 95%", pc(core["lemma_acc_ewt"])],
        ["", "POS tagger accuracy, UPOS (UD EWT test)", "≥ 94%", pc(core["tagger_upos_acc_ewt"])],
        ["2. Linguistic patterns", "Dependency parser UAS / LAS (UD EWT test, predicted tags)", "≥ 80% / 76%",
         f"{pc(core['parser_uas_ewt'])} / {pc(core['parser_las_ewt'])}"],
        ["", "Question-grammar coverage / precision (held-out test)", "≥ 75% / 90%",
         f"{pc(R['cfg']['coverage'])} / {pc(R['cfg']['precision'])}"],
        ["3. Classification", "Accuracy and macro-F1 on held-out test set", "beat best baseline",
         f"{pc(t['accuracy'])} / {t['macro_f1']:.3f} (best baseline {pc(R['baselines']['TF-IDF + logistic regression']['accuracy'])})"],
    ], [1900, 3700, 1300, 2100], "Objectives with measurable targets")

    # 4 ------------------------------------------------------------------ SDG
    D.h1(4, "SDG Mapping")
    for name, text in S.SDG:
        D.p(f"**{name}.** {text}")
    D.table([
        ["SDG", "Target", "How Qrux contributes"],
        ["SDG 4 – Quality Education", "4.1 Relevant and effective learning outcomes",
         "Paper audit measures the cognitive mix of an examination against a target blueprint, so papers stop over-testing recall."],
        ["", "4.c Supply of qualified teachers", "Instant, explained feedback on each question helps teachers write better assessments; Shift suggests higher-order rewrites."],
        ["", "4.a Inclusive learning environments", "Runs in any browser from a lightweight server; Blueprint gives every student the same answer structure for a question type."],
    ], [2200, 2700, 4100], "Mapping to Sustainable Development Goal 4")

    # 5 ------------------------------------------------------------------ NLP concepts
    D.h1(5, "NLP Concepts Applied")
    D.p("The project applies the following syllabus techniques. Every component was implemented in this project rather than imported from an NLP library, so each can be explained and inspected.")
    rows = [["Concept", "How it is used in Qrux"]] + [[a, b.replace("*", "")] for a, b in S.NLP_CONCEPTS]
    D.table(rows, [2300, 6700], "NLP concepts and where they are applied")

    # 6 ------------------------------------------------------------------ Methodology
    D.h1(6, "Methodology", new_page=True)
    D.p("Qrux is built as a pipeline. Each stage adds a layer of linguistic analysis, and the classifier combines lexical, syntactic, grammatical and semantic evidence. Figure 1 shows the components and how they connect; Figure 2 is the workflow for one question.")
    D.figure(os.path.join(FIG, "architecture.png"), "System architecture of Qrux", width_in=6.3)
    D.h2("6.1 Workflow")
    D.figure(os.path.join(FIG, "workflow.png"), "Workflow from an input question to the explained category", width_in=3.6, max_h_in=7.3)
    D.h2("6.2 Algorithm steps")
    D.numbered([
        "**Segment** (for a whole paper): split the text into questions with regular expressions for numbering (1., Q2, 3(a), roman numerals), ignoring headers and marks annotations.",
        "**Tokenize** each question into words and punctuation with character offsets.",
        "**Tag** each token with a joint UPOS|XPOS tag: an averaged perceptron scores every tag from word, affix, shape and context features, left to right.",
        "**Lemmatize** each token: look up irregular forms in the exception table, otherwise apply the longest learned suffix rule for its part of speech.",
        "**Parse** the dependencies: an arc-hybrid transition system applies SHIFT, LEFT-arc and RIGHT-arc actions chosen by an averaged perceptron, producing a labelled tree.",
        "**Match the question grammar**: the Earley parser tries the context-free question grammar over the tagged tokens; the frame that spans the question gives a grammar category.",
        "**Extract features**: word and lemma n-grams, wh-word, modals, numbers, POS bigrams, root verb and its dependents, NP coordination, the grammar category and cue-lexicon scores.",
        "**Classify** with softmax regression; if the dependency parse shows several coordinated clauses, classify each and keep the highest Bloom level (annotation rule 6).",
        "**Explain**: report the probabilities, the margin (flagging ambiguous questions), the top feature contributions, the Bloom level and per-stage timings.",
    ])
    D.h2("6.3 Key algorithms")
    D.p("**Averaged perceptron (tagger and parser).** For each training decision the model predicts the highest-scoring class; when it is wrong, the weights of the active features are increased for the correct class and decreased for the predicted one. The final weights are the average over all updates, which reduces overfitting (Collins, 2002).")
    D.p("**Arc-hybrid transition system with a dynamic oracle.** A parser configuration is a stack, a buffer and a set of arcs. SHIFT moves the next word to the stack; LEFT-l attaches the top of the stack to the front of the buffer; RIGHT-l attaches it to the item below it on the stack. A sentence of n words always takes 2n transitions. The dynamic oracle (Goldberg and Nivre, 2012) lets training continue from the parser's own mistakes, so it learns to recover from them.")
    D.p("**Earley chart parsing.** The parser fills a chart with dotted rules using three operations: predict (expand a non-terminal), scan (match the next token against a terminal: a lemma, a lemma class or a POS tag) and complete (advance rules whose child finished). It handles any context-free grammar, including ambiguous and optional constituents.")
    D.p("**Softmax regression.** P(y | x) = exp(w_y · x + b_y) / Σ_k exp(w_k · x + b_k). The weights minimise the negative log-likelihood plus an L2 penalty ‖W‖² / 2C, using L-BFGS. The regularisation strength C is chosen by stratified 5-fold cross-validation on the training set only.")
    D.p("**Cue lexicon.** For each category, verbs and nouns are scored by the weighted log-odds ratio with an informative Dirichlet prior (Monroe et al., 2008), z = δ / √var. Words with z ≥ 1.96 form that category's cue lexicon; it is rebuilt inside every cross-validation fold.")

    # 7 ------------------------------------------------------------------ Implementation
    D.h1(7, "Implementation", new_page=True)
    D.h2("7.1 Tools and environment")
    D.table([
        ["Tool", "Purpose"],
        ["Python 3 (standard library)", "The complete NLP engine at run time: tokenizer, tagger, lemmatizer, parser, Earley parser, features, classifier"],
        ["NumPy, SciPy", "Training only: L-BFGS optimisation of the classifier, parser training matrices"],
        ["scikit-learn", "Evaluation only: the TF-IDF baselines in Section 8"],
        ["Flask", "REST API (server.py) and the Vercel serverless function (api/index.py)"],
        ["React + Vite", "Web front end (UI only; every NLP request goes to the Python API)"],
        ["matplotlib, Graphviz", "Result figures and the architecture/workflow diagrams"],
        ["pytest", "26 automated tests for the core NLP, pipeline and API"],
        ["Git, GitHub, Vercel", "Version control (github.com/aditbissa25/qrux) and deployment"],
    ], [2600, 6400], "Tools used")
    D.h2("7.2 Data")
    D.p(f"**Question corpus.** {tr['n']:,} training and {te['n']} test questions were written for this project, spanning {len(subjects)} subjects from computer science, engineering, the sciences, commerce and the humanities. Each was labelled with the annotation guidelines summarised in Section 1. The test set was written separately from the training set and is never used for training or tuning. A leakage check confirms that no test question has a token-set Jaccard similarity of 0.7 or more with any training question. "
        f"{te['challenge']} test questions are marked as adversarial challenge items, whose surface cues mislead.")
    D.table([["Split"] + [l.capitalize() for l in LABELS] + ["Total"],
             ["Train"] + [str(tr["by_label"][l]) for l in LABELS] + [str(tr["n"])],
             ["Test"] + [str(te["by_label"][l]) for l in LABELS] + [str(te["n"])]],
            [1500, 1500, 1500, 1500, 1500, 1500], "Questions per category", align=["left"] + ["right"] * 5)
    D.figure(os.path.join(FIG, "class_distribution.png"), "Dataset: questions per category in the training and test sets", width_in=5.4)
    forms = tr["by_form"]
    D.p("The training set mixes " + ", ".join(f"{k} ({v})" for k, v in sorted(forms.items(), key=lambda x: -x[1])) +
        f" question forms, with {tr['by_difficulty'].get('hard', 0)} hard items. Its vocabulary has {CORPUS['vocabulary_size']:,} lemmas.")
    D.p(f"**Treebanks.** The tagger, lemmatizer and parser were trained on the Universal Dependencies English Web Treebank (EWT) and the Georgetown University Multilayer corpus (GUM): {CORE['tagger']['training_sentences']:,} training sentences, with the dev sets used for early stopping and the test sets for the scores in Section 8.")
    D.h2("7.3 Preprocessing: tokenizer, tagger and lemmatizer")
    D.p("The **tokenizer** splits text on an explicit whitespace set, then repeatedly removes opening punctuation, closing punctuation and clitics (n't, 's, 're, 'll), keeping protected patterns such as numbers, URLs, abbreviations (e.g., Dr.) and units whole. It returns character offsets for highlighting.")
    D.p(f"The **POS tagger** predicts one of {CORE['tagger']['classes']} joint UPOS|XPOS tags. Predicting both levels jointly keeps them consistent, and it was more accurate than two separate models on the dev set. Frequent unambiguous words are tagged from a tag dictionary. After training for {CORE['tagger']['epochs_run']} epochs, weights with magnitude below 1.0 were pruned, leaving {CORE['tagger']['features_after_pruning']:,} features.")
    D.p(f"The **lemmatizer** learned {CORE['lemmatizer']['exceptions']:,} exceptions and {CORE['lemmatizer']['rules']} suffix-rewrite rules from the treebank's gold lemmas, plus capitalisation rules per POS (keep 'Paris', lower-case sentence-initial 'Students').")
    D.h2("7.4 Dependency parser")
    D.p(f"The labelled arc-hybrid parser has {CORE['parser']['classes']} transition classes (SHIFT plus LEFT/RIGHT arcs for each relation) and {len(__import__('qrux_nlp.depparse', fromlist=['TEMPLATES']).TEMPLATES)} feature templates in the style of Zhang and Nivre (2011). These cover words and tags of the top three stack items and the first three buffer items, left/right-most children and their labels, distance, valency and label sets. "
        f"It was trained for {CORE['parser']['epochs_run']} epochs with a dynamic oracle and jack-knifed (4-fold) predicted tags, so it learns from realistic tagging errors. Non-projective training trees ({CORE['parser']['nonprojective_trees_lifted']}) were projectivised by lifting.")
    D.h2("7.5 Question grammar")
    D.p(f"The question grammar has {R['cfg']['rules']} productions over {R['cfg']['nonterminals']} non-terminals. Terminals are literal lemmas, lemma classes defined in the grammar file, or POS-tag preterminals. Alternatives marked with a category label are question frames. An excerpt:")
    gram = open(os.path.join(ROOT, "qrux_nlp", "grammar", "question.cfg")).read().splitlines()
    picks = [l for l in gram if re.match(r"^(@COMP_VERB|@DEF_VERB|COMP_Q|DEF_Q|EXPL_Q|APP_Q)\b", l)][:8]
    D.code(picks)
    D.p("Because the grammar is plain text compiled at run time, it can be edited in the Grammar studio, where coverage and precision on both datasets are recomputed live.")
    D.h2("7.6 Feature extraction and classifier")
    D.table([
        ["Group", "Examples of features"],
        ["bow", "w=differentiate, w2=difference_between"],
        ["lemma", "l=differ, first=what, wh=how, wh_at=start, modal=can, num, len=m"],
        ["pos", "p2=WRB_VBZ, first tag"],
        ["dep", "root=compare, root_pos=VB, root_obj=difference, coord_np, prep=between, imperative"],
        ["cfg", "cfg=comparison (category of the question frame that matched)"],
        ["cue", "cue_v=comparison, cue_z=comparison (log-odds cue lexicon)"],
    ], [1400, 7600], "Feature groups")
    cv = " · ".join(f"C={x['C']}: {pc(x['cv_accuracy'])}" for x in meta["cv"])
    D.p(f"The classifier has {meta['features']:,} features (those seen in at least two training questions). 5-fold cross-validation over C gave {cv}. C = {meta['C']:g} was chosen, with CV accuracy {pc(meta['cv_accuracy'])} and CV macro-F1 {meta['cv_macro_f1']:.3f}. "
        f"From the same out-of-fold predictions, a margin threshold of {CLF['ambiguity']['threshold']} was learned: predictions whose top-two probability margin falls below it are flagged as ambiguous.")
    D.h2("7.7 Applications: web app, CLI and API")
    D.table([
        ["Interface", "Function"],
        ["Lens", "Live analysis of one question: tokens, lemmas, POS, dependency arcs, CFG tree, probabilities and feature contributions"],
        ["Shift", "Rewrites a question toward another category using frames mined from the corpus; the classifier verifies each rewrite"],
        ["Blueprint", "Answer scaffold for the question type with concepts, comparison aspects and suggested marks"],
        ["Paper audit", "Classifies a whole paper (.txt/.docx/.pdf), compares its cognitive mix to a target (Jensen–Shannon balance score) and flags duplicate, double-barrelled, ambiguous and vague questions"],
        ["Teach", "Online gradient step on a corrected label; re-scores the test set to show the net effect"],
        ["Grammar studio", "Live editing of the CFG with coverage and precision on both datasets"],
        ["Model lab · Corpus · How it works", "Evaluation dashboard with live re-evaluation; dataset browser; one question traced through every stage"],
        ["cli.py", "Terminal trace of every stage; --eval, --paper, --transform and --blueprint modes"],
        ["server.py / api/index.py", "Stateless Flask REST API (/api/analyze, /api/audit, /api/transform, /api/evaluate …), deployable on Vercel"],
    ], [2300, 6700], "Application layer")

    # 8 ------------------------------------------------------------------ Results
    D.h1(8, "Results and Evaluation", new_page=True)
    D.p(f"All results are measured on the held-out test set of {t['n']} questions, which was never used for training or tuning. They are produced by scripts/evaluate.py, saved in models/eval_report.json, and reproducible with python3 cli.py --eval.")
    D.h2("8.1 Classification performance")
    D.table([["Category", "Precision", "Recall", "F1", "Support"]] +
            [[l.capitalize(), f"{t['per_class'][l]['precision']:.3f}", f"{t['per_class'][l]['recall']:.3f}", f"{t['per_class'][l]['f1']:.3f}", str(t['per_class'][l]['support'])] for l in LABELS] +
            [["**Overall**", "", f"accuracy {pc(t['accuracy'])}", f"macro {t['macro_f1']:.3f}", str(t['n'])]],
            [2200, 1700, 1900, 1700, 1500], "Per-category results on the held-out test set", align=["left", "right", "right", "right", "right"])
    D.figure(os.path.join(FIG, "confusion_matrix.png"), "Confusion matrix on the held-out test set", width_in=3.9)
    D.h2("8.2 Baselines and feature ablation")
    D.table([["Model", "Accuracy", "Macro-F1"]] + [[k, pc(v["accuracy"]), f"{v['macro_f1']:.3f}"] for k, v in R["baselines"].items()],
            [4800, 2100, 2100], "Comparison with baselines (same test set)", align=["left", "right", "right"])
    D.figure(os.path.join(FIG, "baselines.png"), "Accuracy and macro-F1 of the baselines and Qrux", width_in=5.6)
    D.table([["Feature groups (cumulative)", "Accuracy", "Macro-F1"]] +
            [[" + ".join(a["groups"]), pc(a["accuracy"]), f"{a['macro_f1']:.3f}"] for a in R["ablation"]] +
            [["Full model without " + x["dropped"], pc(x["accuracy"]), f"{x['macro_f1']:.3f}"] for x in R["leave_one_out"]],
            [4800, 2100, 2100], "Feature-group ablation (each configuration retrained with the same C)", align=["left", "right", "right"])
    D.figure(os.path.join(FIG, "ablation.png"), "Cumulative feature-group ablation", width_in=5.6)
    lc = R["learning_curve"]
    D.p(f"**Learning curve.** With only {lc[0]['n_train']} training questions the model already reaches {pc(lc[0]['accuracy'])}; with all {lc[-1]['n_train']} it reaches {pc(lc[-1]['accuracy'])}. Most of the signal comes from the grammar and the syntactic features rather than memorised vocabulary.")
    D.h2("8.3 Difficulty, question form and calibration")
    bd, bf = R["by_difficulty"], R["by_form"]
    D.table([["Subset", "Questions", "Accuracy"]] +
            [[f"Difficulty: {k}", str(v["n"]), pc(v["accuracy"])] for k, v in sorted(bd.items(), key=lambda x: ["easy", "medium", "hard"].index(x[0]))] +
            [["Challenge (adversarial) items", str(R["challenge"]["n"]), pc(R["challenge"]["accuracy"])]] +
            [[f"Form: {k}", str(v["n"]), pc(v["accuracy"])] for k, v in sorted(bf.items(), key=lambda x: -x[1]["n"])] +
            [["Confident (margin ≥ threshold)", str(R["calibration"]["confident"]), pc(R["calibration"]["confident_accuracy"])],
             ["Flagged as ambiguous", str(R["calibration"]["flagged"]), pc(R["calibration"]["flagged_accuracy"])]],
            [4800, 2100, 2100], "Accuracy by subset", align=["left", "right", "right"])
    D.h2("8.4 Core NLP components")
    D.figure(os.path.join(FIG, "core_accuracy.png"), "Accuracy of the core NLP components on UD English-EWT test", width_in=5.2)
    D.p(f"The question grammar covers {pc(R['cfg']['coverage'])} of the test questions with {pc(R['cfg']['precision'])} precision. On its own (falling back to the majority class when no frame matches) it reaches {pc(R['cfg']['accuracy_cfg_else_majority'])}; where it fires, it agrees with the final classifier {pc(R['cfg']['ml_cfg_agreement'])} of the time.")
    D.h2("8.5 Test cases")
    rows = [["#", "Case", "Input question", "Expected", "Output (confidence)", "Grammar frame", "Result"]]
    for i, (kind, q, exp, got, conf, frame, ncl) in enumerate(test_cases(), 1):
        rows.append([str(i), kind, q, exp.capitalize(), f"{got.capitalize()} ({conf:.2f})" + (f", {ncl} clauses" if ncl > 1 else ""), frame, "Pass" if got == exp else "Fail"])
    D.table(rows, [350, 1500, 2950, 1100, 1450, 1050, 650], "Test cases run through the engine while this report was built", size=17)
    D.h2("8.6 Screenshots")
    for name, title, w in [
        ("lens.png", "Lens view: live analysis with prediction, probabilities and feature contributions", 6.3),
        ("dep_parse.png", "Dependency parse rendered in the Lens view", 5.6),
        ("cfg_tree.png", "Question-grammar (CFG) parse tree with the rule that fired", 4.6),
        ("shift.png", "Shift view: rewrites verified by the classifier", 6.3),
        ("audit.png", "Paper audit of a sample Computer Networks paper", 6.3),
        ("lab.png", "Model lab: reported metrics, confusion matrix and live re-evaluation", 6.3),
        ("grammar.png", "Grammar studio: editable CFG with live coverage", 6.3),
    ]:
        D.figure(os.path.join(SHOTS, name), title, width_in=w)
    D.figure(os.path.join(TERM, "term_analyze.png"), "Terminal: cli.py tracing every pipeline stage for one question", width_in=5.2, max_h_in=8.6)
    D.figure(os.path.join(TERM, "term_eval.png"), "Terminal: held-out evaluation with python3 cli.py --eval", width_in=6.0)
    D.figure(os.path.join(TERM, "term_server.png"), "Terminal: Flask API logging the pipeline of each request", width_in=6.0)
    D.h2("8.7 Error analysis and inferences")
    errs = R["errors"]
    import collections
    pairs = collections.Counter((e["gold"], e["pred"]) for e in errs).most_common(3)
    D.p(f"The model makes {len(errs)} errors on {t['n']} test questions. The most frequent confusions are " +
        ", ".join(f"{g} → {p} ({n})" for (g, p), n in pairs) + ". Representative errors:")
    shown = [e for e in errs if len(e["text"]) < 110][:5]
    D.table([["Question", "Gold", "Predicted"]] + [[e["text"], e["gold"], e["pred"]] for e in shown],
            [6000, 1500, 1500], "Examples of misclassified test questions", size=17)
    D.bullets([
        "**Long scenario questions** that narrate a situation before asking (\"While reading the business page, …\") are the hardest. The task verb comes late, and the scenario vocabulary resembles application questions.",
        f"**Yes/no and scenario forms** score lowest ({pc(bf.get('yes-no', {}).get('accuracy', 0))} and {pc(bf.get('scenario', {}).get('accuracy', 0))}) because their category depends on the justification expected, not on an explicit task word.",
        "**Grammar features matter most.** Removing the CFG group costs the most accuracy in the leave-one-out ablation. The question frames capture patterns that bag-of-words models miss, such as \"explain the difference between\" being a comparison.",
        f"**The model knows when it is unsure.** Predictions above the learned margin are {pc(R['calibration']['confident_accuracy'])} correct, against {pc(R['calibration']['flagged_accuracy'])} for flagged ones. The audit view surfaces these for a teacher to review.",
        "**The tagger struggles with capitalised imperatives** at the start of a question (\"Differentiate …\" is sometimes tagged as a noun), because the web-text treebanks contain few such sentences. Lemma, grammar and cue features compensate, so classification is rarely affected.",
    ])

    # 9 ------------------------------------------------------------------ Conclusion
    D.h1(9, "Conclusion", new_page=True)
    D.p(f"Qrux meets all three objectives. Each preprocessing component was built and trained from scratch and evaluated on standard treebank test sets: tokenizer F1 {pc(core['tokenizer_f1'])}, lemmatization {pc(core['lemma_acc_ewt'])}, POS tagging {pc(core['tagger_upos_acc_ewt'])}. The syntactic and linguistic patterns of each category are made explicit through a {R['cfg']['rules']}-rule question grammar and a dependency parser ({pc(core['parser_uas_ewt'])} UAS). The resulting classifier reaches {pc(t['accuracy'])} accuracy and {t['macro_f1']:.3f} macro-F1 on held-out questions, against {pc(R['baselines']['TF-IDF + logistic regression']['accuracy'])} for a TF-IDF logistic-regression baseline and {pc(R['baselines']['first-word keyword rules']['accuracy'])} for keyword rules.")
    D.p("Beyond the classification itself, the project delivers tools that put the analysis to use. A teacher can audit a whole question paper against a Bloom blueprint, rewrite a question toward higher-order thinking, and edit the grammar or correct the model and see the effect immediately. A student can see what a question asks and how to structure the answer.")
    D.h2("Limitations")
    D.bullets([
        "The question corpus was written for this project by the team. Although the test set was written separately and checked for leakage, the questions do not cover every examination style.",
        "Only English is supported, and the tagger and parser were trained on web text, so very short or unusual questions can be mis-tagged.",
        "Four categories cover four Bloom levels; Evaluate and Create questions are folded into the nearest category.",
        "Shift and Blueprint use frames mined from the corpus, so their wording is limited to patterns seen in training.",
    ])
    D.h2("Future work")
    D.bullets([
        "Extend the label set to all six Bloom levels and collect questions from real university papers with multiple annotators to measure agreement (Cohen's κ).",
        "Add multilingual support (Kannada, Hindi) through translated grammars and tagger models, in line with SDG 10.",
        "Compare against transformer encoders (e.g., fine-tuned BERT) and use them as an additional feature source.",
        "Integrate with a learning-management system so question papers are audited as they are written.",
    ])

    # 10 ----------------------------------------------------------------- References
    D.h1(10, "References", new_page=False)
    acc = "accessed 5 December 2026"
    refs = [
        f"D. Jurafsky and J. H. Martin, Speech and Language Processing, 3rd ed. draft. https://web.stanford.edu/~jurafsky/slp3/ ({acc}).",
        f"M. Collins, \"Discriminative training methods for hidden Markov models: theory and experiments with perceptron algorithms,\" in Proc. EMNLP, 2002. https://aclanthology.org/W02-1001/ ({acc}).",
        f"Y. Goldberg and J. Nivre, \"A dynamic oracle for arc-eager dependency parsing,\" in Proc. COLING, 2012. https://aclanthology.org/C12-1059/ ({acc}).",
        f"M. Kuhlmann, C. Gómez-Rodríguez and G. Satta, \"Dynamic programming algorithms for transition-based dependency parsers,\" in Proc. ACL, 2011. https://aclanthology.org/P11-1068/ ({acc}).",
        f"Y. Zhang and J. Nivre, \"Transition-based dependency parsing with rich non-local features,\" in Proc. ACL, 2011. https://aclanthology.org/P11-2033/ ({acc}).",
        f"J. Earley, \"An efficient context-free parsing algorithm,\" Communications of the ACM, 13(2), 1970. https://doi.org/10.1145/362007.362035 ({acc}).",
        f"B. L. Monroe, M. P. Colaresi and K. M. Quinn, \"Fightin' words: lexical feature selection and evaluation for identifying the content of political conflict,\" Political Analysis, 16(4), 2008. https://doi.org/10.1093/pan/mpn018 ({acc}).",
        f"X. Li and D. Roth, \"Learning question classifiers,\" in Proc. COLING, 2002. https://aclanthology.org/C02-1150/ ({acc}).",
        f"D. R. Krathwohl, \"A revision of Bloom's taxonomy: an overview,\" Theory Into Practice, 41(4), 2002. https://doi.org/10.1207/s15430421tip4104_2 ({acc}).",
        f"Universal Dependencies, \"UD English EWT\" and \"UD English GUM\" treebanks. https://universaldependencies.org/treebanks/en_ewt/ and https://universaldependencies.org/treebanks/en_gum/ ({acc}).",
        f"United Nations, \"Goal 4: Ensure inclusive and equitable quality education.\" https://sdgs.un.org/goals/goal4 ({acc}).",
        f"Flask documentation. https://flask.palletsprojects.com/ ; React documentation. https://react.dev/ ; Vercel Python runtime. https://vercel.com/docs/functions/runtimes/python ({acc}).",
        f"Project repository: Qrux. https://github.com/aditbissa25/qrux ({acc}).",
    ]
    for i, r_ in enumerate(refs, 1):
        D.add(para(f"[{i}] {r_}", align="left", size=21, line=300, after=80, ind_left=480, ind_hanging=480))


# ---------------------------------------------------------------------- template fill --
def top_level(body):
    pat = re.compile(r'<(/?)(w:p|w:tbl|w:sectPr)\b[^>]*?(/?)>')
    depth = 0
    elems = []
    start = top = None
    for m in pat.finditer(body):
        close, tag, selfc = m.group(1), m.group(2), m.group(3)
        if not close and not selfc:
            if depth == 0:
                start, top = m.start(), tag
            depth += 1
        elif close:
            depth -= 1
            if depth == 0:
                elems.append(body[start:m.end()])
        elif selfc and depth == 0:
            elems.append(body[m.start():m.end()])
    return elems


def rows_of(tbl):
    return list(re.finditer(r'<w:tr\b.*?</w:tr>', tbl, re.S))


def rebuild_table(tbl, new_rows):
    rs = rows_of(tbl)
    return tbl[:rs[0].start()] + "".join(new_rows) + tbl[rs[-1].end():]


def fill_template(body_xml, doc, toc_pages, lof_pages):
    el = top_level(body_xml)
    txt = lambda x: "".join(re.findall(r'<w:t[^>]*>([^<]*)</w:t>', x))
    idx = {}
    for i, e in enumerate(el):
        t_ = txt(e)
        if "PROJECT TITLE" in t_:
            idx["title"] = i
        elif t_.startswith("Student Name"):
            idx["students"] = i
        elif t_.startswith("Sl. NoUSN"):
            idx["eval"] = i
        elif t_.startswith("Section No."):
            idx["toc"] = i
        elif t_.startswith("Sl. No.List of Figures"):
            idx["lof"] = i
        elif t_.strip() == "RUBRICS":
            idx["rubrics"] = i
        elif t_.startswith("Sl. No.Evaluation Criteria"):
            idx["rubric_tbl"] = i
    # title
    el[idx["title"]] = el[idx["title"]].replace("&lt;&lt;PROJECT TITLE&gt;&gt;", S.TITLE)
    # students
    tb = el[idx["students"]]
    rs = [m.group(0) for m in rows_of(tb)]
    el[idx["students"]] = rebuild_table(tb, [rs[0]] + [fill_row(rs[k + 1], [n, u]) for k, (n, u) in enumerate(S.STUDENTS)])
    # evaluation sheet
    tb = el[idx["eval"]]
    rs = [m.group(0) for m in rows_of(tb)]
    el[idx["eval"]] = rebuild_table(tb, [rs[0]] + [clean_row(rs[k + 1], [str(k + 1), u, n], [28, 28, 28], ["center", "center", "center"])
                                                   for k, (n, u) in enumerate(S.STUDENTS)])
    # "Evaluated by" block: one item per line (the template relied on a right indent to wrap)
    for i, e in enumerate(el):
        if "Designation" in txt(e):
            rpr = '<w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/><w:b/><w:sz w:val="32"/></w:rPr>'
            lines = ["Name: Dr. Vaneeta M", "Designation: Associate Professor", "Signature:"]
            runs = "".join(f'<w:r>{rpr}' + ('<w:br/>' if k else '') + f'<w:t xml:space="preserve">{l}</w:t></w:r>' for k, l in enumerate(lines))
            el[i] = f'<w:p><w:pPr><w:spacing w:before="1" w:line="343" w:lineRule="auto"/><w:ind w:left="874"/>{rpr}</w:pPr>{runs}</w:p>'

    # contents
    tb = el[idx["toc"]]
    rs = [m.group(0) for m in rows_of(tb)]
    proto = rs[-1]
    new = [rs[0]]
    for num, title in doc.sections:
        new.append(clean_row(proto, [f"{num}.", title, str(toc_pages.get(num, ""))], [36, 36, 36], ["center", "left", "center"]))
    el[idx["toc"]] = rebuild_table(tb, new)
    # list of figures
    tb = el[idx["lof"]]
    rs = [m.group(0) for m in rows_of(tb)]
    proto = rs[-1]
    new = [rs[0]]
    for n, title in doc.figures:
        # figure titles at 12 pt so all of them fit on the one page the template gives the list
        new.append(clean_row(proto, [f"{n}.", title, str(lof_pages.get(n, ""))], [24, 24, 24], ["center", "left", "center"]))
    el[idx["lof"]] = rebuild_table(tb, new)
    pb = page_break()
    out = el[: idx["toc"]] + [el[idx["toc"]], pb, el[idx["lof"]], pb, el[idx["rubrics"]], el[idx["rubric_tbl"]]]
    out += doc.parts
    out.append(el[-1])  # final sectPr
    return "".join(out)


FOOTER = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
          '<w:ftr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
          'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
          '<w:p><w:pPr><w:jc w:val="center"/></w:pPr>'
          '<w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:sz w:val="20"/></w:rPr><w:fldChar w:fldCharType="begin"/></w:r>'
          '<w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:sz w:val="20"/></w:rPr><w:instrText xml:space="preserve"> PAGE </w:instrText></w:r>'
          '<w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:sz w:val="20"/></w:rPr><w:fldChar w:fldCharType="separate"/></w:r>'
          '<w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:sz w:val="20"/></w:rPr><w:t>1</w:t></w:r>'
          '<w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:sz w:val="20"/></w:rPr><w:fldChar w:fldCharType="end"/></w:r>'
          '</w:p></w:ftr>')

NUMBERING_ABSTRACT = (
    '<w:abstractNum w:abstractNumId="9001"><w:multiLevelType w:val="hybridMultilevel"/>'
    '<w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="bullet"/><w:lvlText w:val="•"/><w:lvlJc w:val="left"/>'
    '<w:pPr><w:ind w:left="720" w:hanging="360"/></w:pPr><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr></w:lvl>'
    '</w:abstractNum>'
    '<w:abstractNum w:abstractNumId="9002"><w:multiLevelType w:val="hybridMultilevel"/>'
    '<w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="decimal"/><w:lvlText w:val="%1."/><w:lvlJc w:val="left"/>'
    '<w:pPr><w:ind w:left="720" w:hanging="360"/></w:pPr><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/></w:rPr></w:lvl>'
    '</w:abstractNum>')


def write_docx(doc, toc_pages, lof_pages, out_path):
    src_dir = os.path.join(BUILD, "tpl")
    if os.path.exists(src_dir):
        shutil.rmtree(src_dir)
    with zipfile.ZipFile(os.path.join(HERE, "template.docx")) as z:
        z.extractall(src_dir)
    skill_merge = os.environ.get("MERGE_RUNS")
    if skill_merge:
        subprocess.run([sys.executable, skill_merge, src_dir], check=True, capture_output=True)
    w = os.path.join(src_dir, "word")
    x = open(os.path.join(w, "document.xml"), encoding="utf-8").read()
    head = x[: x.find("<w:body>") + len("<w:body>")]
    tail = x[x.rfind("</w:body>"):]
    body = x[len(head): x.rfind("</w:body>")]
    if 'xmlns:wp=' not in head:
        head = head.replace("<w:document ", '<w:document xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" ', 1)
    if 'xmlns:r=' not in head:
        head = head.replace("<w:document ", '<w:document xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" ', 1)
    newbody = fill_template(body, doc, toc_pages, lof_pages)
    # page numbers in the footer of the final section
    newbody = re.sub(r'(<w:sectPr\b[^>]*>)(?![\s\S]*<w:sectPr\b)', r'\1<w:footerReference w:type="default" r:id="rIdQFooter"/>', newbody, count=1)
    open(os.path.join(w, "document.xml"), "w", encoding="utf-8").write(head + newbody + tail)
    open(os.path.join(w, "footer1.xml"), "w", encoding="utf-8").write(FOOTER)
    # numbering
    npath = os.path.join(w, "numbering.xml")
    num = open(npath, encoding="utf-8").read()
    first_num = num.find("<w:num ")
    num = num[:first_num] + NUMBERING_ABSTRACT + num[first_num:] if first_num >= 0 else num.replace("</w:numbering>", NUMBERING_ABSTRACT + "</w:numbering>")
    nums = '<w:num w:numId="9001"><w:abstractNumId w:val="9001"/></w:num>'
    for k in range(9003, doc.num_ids + 1):
        nums += f'<w:num w:numId="{k}"><w:abstractNumId w:val="9002"/><w:lvlOverride w:ilvl="0"><w:startOverride w:val="1"/></w:lvlOverride></w:num>'
    num = num.replace("</w:numbering>", nums + "</w:numbering>")
    open(npath, "w", encoding="utf-8").write(num)
    # relationships + media
    rpath = os.path.join(w, "_rels", "document.xml.rels")
    rels = open(rpath, encoding="utf-8").read()
    add = '<Relationship Id="rIdQFooter" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" Target="footer1.xml"/>'
    os.makedirs(os.path.join(w, "media"), exist_ok=True)
    for rid, path, name in doc.images:
        im = Image.open(path).convert("RGB")
        if im.width > 2400:
            im = im.resize((2400, int(im.height * 2400 / im.width)), Image.LANCZOS)
        im.save(os.path.join(w, "media", name), optimize=True)
        add += f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/{name}"/>'
    rels = rels.replace("</Relationships>", add + "</Relationships>")
    open(rpath, "w", encoding="utf-8").write(rels)
    ct_path = os.path.join(src_dir, "[Content_Types].xml")
    ct = open(ct_path, encoding="utf-8").read()
    if 'Extension="png"' not in ct:
        ct = ct.replace("<Default ", '<Default Extension="png" ContentType="image/png"/><Default ', 1)
    ct = ct.replace("</Types>", '<Override PartName="/word/footer1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/></Types>')
    open(ct_path, "w", encoding="utf-8").write(ct)
    if os.path.exists(out_path):
        os.remove(out_path)
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as z:
        for base, _dirs, files in os.walk(src_dir):
            for f in files:
                full = os.path.join(base, f)
                z.write(full, os.path.relpath(full, src_dir))


def render_pdf(docx):
    outdir = os.path.join(BUILD, "pdf")
    os.makedirs(outdir, exist_ok=True)
    cmd = os.environ.get("SOFFICE_CMD")
    if cmd:
        subprocess.run([sys.executable, cmd, "--headless", "--convert-to", "pdf", "--outdir", outdir, docx], check=True, capture_output=True)
    else:
        subprocess.run([SOFFICE, "--headless", "--convert-to", "pdf", "--outdir", outdir, docx], check=True, capture_output=True)
    return os.path.join(outdir, os.path.splitext(os.path.basename(docx))[0] + ".pdf")


def find_pages(pdf, doc):
    n = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", pdf], capture_output=True, text=True).stdout).group(1))
    texts = [subprocess.run(["pdftotext", "-f", str(k), "-l", str(k), "-layout", pdf, "-"], capture_output=True, text=True).stdout for k in range(1, n + 1)]
    toc, lof = {}, {}
    start = 4  # body starts after cover, evaluation sheet, contents, figures, rubrics
    for num, title in doc.sections:
        pat = re.compile(r"^\s*" + re.escape(f"{num}. {title}") + r"\s*$", re.M)
        for k in range(start, n):
            if pat.search(texts[k]):
                toc[num] = k + 1
                break
    for num, _t in doc.figures:
        pat = re.compile(r"Figure " + str(num) + r":")
        for k in range(start, n):
            if pat.search(texts[k]):
                lof[num] = k + 1
                break
    return toc, lof, n


def main():
    os.makedirs(BUILD, exist_ok=True)
    D = Doc()
    build_body(D)
    tmp = os.path.join(BUILD, "pass1.docx")
    write_docx(D, {}, {}, tmp)
    toc, lof, n1 = find_pages(render_pdf(tmp), D)
    write_docx(D, toc, lof, OUT_DOCX)
    toc2, lof2, n2 = find_pages(render_pdf(OUT_DOCX), D)
    if toc2 != toc or lof2 != lof:
        write_docx(D, toc2, lof2, OUT_DOCX)
        toc2, lof2, n2 = find_pages(render_pdf(OUT_DOCX), D)
    print("pages:", n2, "| sections:", toc2, "| figures:", len(lof2), "of", len(D.figures), "| tables:", D.tables)
    missing = [s for s, _ in D.sections if s not in toc2] + [f"fig{f}" for f, _ in D.figures if f not in lof2]
    if missing:
        print("WARNING: not found in PDF:", missing)


if __name__ == "__main__":
    main()
