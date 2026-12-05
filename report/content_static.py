"""Narrative text for the report sections that do not depend on measured results."""

TITLE = "QRUX: AUTOMATED EDUCATIONAL QUESTION CLASSIFICATION SYSTEM"
SUBTITLE = "using POS Tagging, Context-Free Grammar and Dependency Parsing"

STUDENTS = [("Adit Bissa", "1MS23AD006"), ("Prajyot Kotekar", "1MS23AD043"), ("Varadaraj Borkar", "1MS23AD062")]

INTRO = [
    "Questions are the basic unit of teaching and assessment. Every examination paper, textbook exercise and classroom discussion is built from them, and each question asks the learner to perform a particular cognitive operation: to recall what a term means, to explain how or why something happens, to compare two ideas, or to apply knowledge to a new situation. Bloom's taxonomy, revised by Anderson and Krathwohl, organises these operations into increasing levels of cognitive demand (Remember, Understand, Apply, Analyze, Evaluate, Create).",
    "In practice, question papers are written by instinct and are rarely audited for this balance. Studies of examination papers repeatedly find that recall-type questions dominate, while higher-order questions are under-represented. Students face the mirror image of this problem: a large share of marks is lost because a learner writes a definition when the examiner expected a comparison, or describes a concept when the question demanded that it be applied to a scenario.",
    "Identifying the category of a question is not a matter of matching the first word. \"Explain the difference between RAM and ROM\" begins with \"explain\" but asks for a comparison; \"What is the significance of the Krebs cycle?\" begins like a definition but asks for an explanation; \"How can a transistor be used to build a switch?\" looks like a how-question but is an application. Getting these right requires the system to understand the grammatical structure of the question: which word is the head, what its arguments are, and which noun phrases are coordinated. This makes question classification a natural and instructive application of core Natural Language Processing techniques.",
    "This project, **Qrux** (\"the crux of every question\"), builds a complete question-intelligence system for this task. It tokenizes, lemmatizes and part-of-speech tags each question, parses it with both a context-free grammar of question forms and a statistical dependency parser, extracts syntactic and semantic features, and classifies the question into one of four categories: **definition**, **explanation**, **comparison** and **application**. Every NLP component, including the POS tagger and the dependency parser, was implemented and trained from scratch in Python. The engine is used through a command-line interface, a REST API and a web application whose interface sends every question to the Python engine.",
]

PROBLEM = [
    "**Problem statement.** Develop an NLP-based system that automatically classifies educational questions into the categories definition, explanation, comparison and application, using tokenization, lemmatization, part-of-speech tagging, context-free grammar, dependency parsing and semantic analysis, and evaluate its classification accuracy on a held-out test set.",
    "**Input.** A single educational question in English (for example, \"Differentiate between TCP and UDP.\"), or a complete question paper containing many numbered questions.",
    "**Output.** The predicted category with a probability for each class, the Bloom's taxonomy level, the linguistic evidence for the decision (POS tags, dependency tree, matched grammar rule and the most influential features), and, for compound questions, a separate label for each clause.",
    "**Scope and assumptions.** Questions are in English and come from school and university subjects. Each question has one dominant category; compound questions are labelled with the highest Bloom level they contain, following written annotation guidelines. The system does not judge whether an answer is correct; it judges what kind of answer the question demands.",
]

OBJECTIVES = [
    "**Preprocess questions using tokenization, lemmatization and POS tagging.** Build a rule-based tokenizer with character offsets, a data-driven lemmatizer and an averaged-perceptron POS tagger trained on the Universal Dependencies English treebanks, and measure each component's accuracy on standard test sets.",
    "**Identify syntactic and linguistic patterns for each category.** Write a context-free grammar of educational question forms parsed with an Earley chart parser, train a transition-based dependency parser, and derive semantic cue lexicons from the training data, so that the patterns that signal each category are explicit and inspectable.",
    "**Classify questions and evaluate accuracy.** Train a multinomial logistic-regression classifier on the extracted features and report accuracy, macro-F1, per-class precision and recall and the confusion matrix on a held-out test set, with baselines and a feature ablation study.",
]

SDG = [
    ("SDG 4 – Quality Education",
     "Target 4.1 asks that schooling lead to relevant and effective learning outcomes, and target 4.c asks for a stronger teaching workforce. Qrux supports both. Teachers can audit a whole question paper in seconds and see whether it tests every cognitive level or only recall, which leads to fairer and more meaningful assessment. Students receive an answer blueprint for each question type, which teaches them to read questions correctly. The tool runs in any web browser without a server or an internet connection after loading, so it is usable in low-resource schools and colleges."),
]

NLP_CONCEPTS = [
    ("Tokenization", "Splitting raw text into words and punctuation with a regular-expression tokenizer that handles clitics (don't → do + n't), abbreviations, decimals, URLs and marks annotations such as \"(5 marks)\", while keeping character offsets for highlighting."),
    ("Morphology and lemmatization", "Reducing inflected forms to their dictionary form (differs → differ, studies → study, better → good) with an exception lexicon and suffix-rewrite rules learned from the treebank's gold lemmas, conditioned on the part of speech."),
    ("Part-of-speech tagging", "Assigning Universal (UPOS) and Penn Treebank (XPOS) tags with an averaged perceptron, a discriminative sequence model that uses word, affix, shape and context features with greedy left-to-right decoding."),
    ("Context-free grammar (CFG)", "A hand-written grammar of educational question forms (for example, COMP_Q → COMP_VERB BETWEEN NP CONJ NP) parsed with the Earley chart-parsing algorithm, which handles any CFG including left-recursive and ambiguous rules."),
    ("Dependency parsing", "Recovering head–dependent relations (nsubj, obj, conj, advmod, mark…) with a transition-based arc-eager parser trained with an averaged perceptron, which exposes the main verb, its object and coordinated noun phrases."),
    ("Lexical semantics", "Cue lexicons of verbs and nouns that characterise each category, derived automatically from the training data with the weighted log-odds ratio with an informative Dirichlet prior, rather than written by hand."),
    ("Text classification", "Multinomial logistic regression (softmax) over sparse lexical, syntactic and semantic features with L2 regularisation, with the regularisation strength chosen by stratified 5-fold cross-validation."),
    ("Evaluation", "Accuracy, precision, recall, F1-score, macro-averaging, confusion matrices, baselines, ablation studies and learning curves on a held-out test set that is never used for training or tuning."),
]
