# Qrux — design research

Time-boxed survey (about 20 minutes) of the best tools in this product's two worlds,
NLP visualisers and assessment/edtech, plus the product-design references the brief named.
For each: what it does well, the pattern Qrux adopts, and where Qrux goes further.

## NLP visualisers

| Product | What it does well | Pattern we adopt | Where Qrux goes further |
|---|---|---|---|
| **spaCy displaCy** (dep + ent) | The reference dependency view: words on a baseline, POS under each word, arcs above with the relation label on the arc; a "compact" mode with square arrows; one SVG that can be exported. | Words-on-baseline with arcs above, label on the arc apex, arrowhead at the dependent, arc height by span length. | Arcs are coloured by relation *family* (core argument / modifier / function word / clause link) with a legend; hovering a word lights its head and its children and dims the rest; the same token is linked to the token strip, the CFG tree and the feature list, so one hover explains a word everywhere. Arcs animate in once (draw-on), and never under reduced motion. |
| **Stanford CoreNLP (corenlp.run)** | One input, many annotators stacked (tokens, POS, lemmas, NER, parse, dependencies) rendered with brat; good for comparing layers. | Layered annotations of the *same* sentence stacked vertically: tokens, lemmas, tags, dependencies, constituency. | The layers are live (debounced as you type) and run fully in the browser in a Web Worker; each layer reports its own measured time in a stage waterfall. |
| **AllenNLP Interpret / Google LIT** | Instance-level explanations: saliency maps showing which tokens drove the prediction; LIT puts salience, metrics and counterfactual generation in one workspace. | A "Why?" panel with signed per-feature contributions, and counterfactual generation. | Qrux's model is linear, so contributions are *exact* (weight × value), not gradient approximations. Counterfactuals are closed-loop: Shift rewrites a question toward a target category and shows only rewrites the classifier itself verifies. |
| **Google Cloud Natural Language demo** | Clean tabbed result panels (entities, sentiment, syntax) with a morphology table and dependency tree per token. | A per-token table (text, lemma, UPOS, XPOS, head, relation) under the visual parse. | Token table cells are interactive and cross-highlight the arcs and tree. |
| **Hugging Face model widgets** | The simplest possible inference UX: a text box, example inputs from the model card, ranked label/score bars. | Ranked calibrated probability bars for all four classes, with examples one click away. | Examples are sampled from the held-out test set rather than hand-picked, the margin between the top two classes is shown, and a learned threshold flags an *ambiguous* verdict instead of over-claiming. |
| **Prodigy (Explosion)** | Annotation reduced to one decision at a time; keyboard shortcuts for every action (accept/reject/ignore/undo); progress always visible. | Single-decision Teach flow driven by keys 1–4; undo via reset; visible counters. | Teaching updates the model *in the browser* immediately and animates the before/after probability shift, then re-measures held-out accuracy so the student sees the cost or benefit of one correction. |

## Assessment and edtech tools

| Product | What it does well | Pattern we adopt | Where Qrux goes further |
|---|---|---|---|
| **Quillionz** | Paste 300–3,000 words of text and get generated questions across types; supports pitching questions at different Bloom levels. | Paste-a-document entry point; Bloom levels as the shared vocabulary with teachers. | Qrux audits an existing *question paper* (paste, .txt, .docx or .pdf): it segments numbered items, classifies each, and measures the paper's cognitive mix against a blueprint the teacher sets. |
| **Quizizz / Wayground AI toolkit (Bloom's question generator)** | Generates higher- and lower-order questions from a text, labelled by Bloom level. | Rewrite a question toward a chosen level. | Every rewrite is re-classified by the same model; unverified candidates are shown as such, so the tool never claims a level it cannot measure. |
| **Gradescope (Turnitin)** | Per-question and per-rubric-item statistics; an insights panel that flags problem questions; assignment-level data export. | Per-item table with flags, a summary score, and export. | Flags are linguistic (duplicate, double-barrelled, ambiguous, vague) and computed *before* the exam is sat; export is Markdown/CSV/JSON via a Copy button (downloads only where the page is not sandboxed). |

## Product-design references

| Reference | Pattern we adopt |
|---|---|
| **Linear** | Theme built from a few variables in a perceptual colour space (LCH/OKLCH) so light and dark are generated, not hand-tuned; low-noise surfaces, soft borders, structure without clutter. Qrux defines its category colours in OKLCH and validates them for colour-vision deficiency. |
| **Vercel Geist** | High-contrast accessible colour scale; strict typographic scale; hairline borders; mono only for genuinely technical strings. |
| **Raycast** | Keyboard-first: a command palette (Cmd/Ctrl+K) that navigates, runs actions and searches content; shortcut hints shown inline as key caps. |
| **Stripe docs / Things / Apple** | Calm density, generous line-height, motion that explains state changes rather than decorating. |

## Design direction derived from the research

* **Concept: slate and chalk, examined.** The dark theme is a matte slate board; the light theme is a cool answer-sheet. The four
  categories are four colours of chalk (blue = definition, green = explanation, plum = comparison, amber = application),
  validated with an OKLab colour-vision check (worst all-pairs deutan/protan ΔE 9.4 dark, 11.4 light) and always paired with a
  glyph, so colour is never the only signal.
* **The question is the specimen.** It is set large in a text serif (Newsreader) like a printed exam paper; every analysis layer
  is an annotation *on* it (arcs above, tags below, the verdict circled like an examiner's mark), not a separate dashboard.
* **Explaining "why" is the hero.** Exact linear contributions, hover-linked to the words that produced them.
* **One orchestrated moment.** On first load a test-set question is typed onto the slate and the analysis assembles as it is typed.
  Everything else moves only in response to the user, and all motion is off under `prefers-reduced-motion`.
* **Keyboard-first.** Cmd/Ctrl+K palette, single-key view switching, `/` to focus the question, `R` for another test question.

Sources consulted: spacy.io/usage/visualizers; explosion.ai/blog/displacy-js-nlp-visualizer; stanfordnlp.github.io/CoreNLP/corenlp-server.html;
allenai.github.io/allennlp-website/interpret (Wallace et al., EMNLP 2019 demo); research.google/blog (LIT);
cloud.google.com/natural-language; huggingface.co/docs/hub/models-widgets; prodi.gy/docs/web-app;
commonsense.org/education/reviews/quillionz; quizizz.com higher-order thinking question generator; turnitin.com/products/gradescope,
help.gradescope.com (assignment and question statistics); linear.app/blog/how-we-redesigned-the-linear-ui; vercel.com/geist;
manual.raycast.com/keyboard-shortcuts.
