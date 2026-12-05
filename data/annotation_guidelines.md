# Annotation Guidelines — Educational Question Categories

Each question gets exactly one label: the **cognitive operation the answer must perform**. Judge by what a good answer would have to do, not by the first word.

| Label | The answer must… | Typical surface forms | Bloom level |
|---|---|---|---|
| `definition` | state what a term/concept **is** or **means**; identify/name a term | What is X? · Define X. · What is meant by X? · What do you mean by X? · What does X stand for? · State the definition of X. · Name the process by which… · What is the term for…? · Give the meaning of X. · Write a short note on what X is. | Remember (L1) |
| `explanation` | describe **how** or **why** something happens/works, its process, causes, role, significance | Explain how/why… · Why does…? · How does X work? · Describe the process/mechanism of… · Discuss the role/significance of… · Elaborate on… · What causes…? · Illustrate the working of… · Justify why… | Understand (L2) |
| `comparison` | relate **two or more** entities: differences, similarities, advantages vs disadvantages, which is better | Compare X and Y. · Differentiate/Distinguish between X and Y. · What is the difference between X and Y? · How does X differ from Y? · X vs Y. · Contrast… · What are the similarities between…? · Which is more suitable, X or Y, and why? · List the pros and cons of X over Y. | Analyze (L4) |
| `application` | **use** knowledge in a concrete situation: solve, calculate, design, implement, predict an outcome, choose an approach for a scenario | Calculate/Compute/Find/Determine… · Solve… · Design/Build/Write a program to… · How can X be used/applied to…? · Apply X to… · Given …, what/how…? · Suggest a method to… for a scenario · What would happen to Y if…? · Use X to… · Demonstrate with a worked example how… | Apply (L3) |

## Tie-break rules (important, these create the "hard" cases)
1. **Comparison beats verb cue.** "Explain the difference between RAM and ROM" → `comparison`. "Define and differentiate X and Y" → `comparison`.
2. **Concrete scenario beats explanation.** "Explain how you would use Dijkstra's algorithm to find the shortest route between two cities in this graph" → `application`.
3. **"How does X work / how is X formed"** (mechanism) → `explanation`; **"How can X be used to …" / "How would you …"** (use in a task) → `application`.
4. **"What is X?"** → `definition`, but **"What is the role/importance/significance/cause of X?"** → `explanation`, **"What is the difference between…"** → `comparison`, **"What is the output/value/result of … given …"** → `application`.
5. **"Describe X"** where X is a thing (describe the structure of a neuron) → `explanation`; "Describe what is meant by X" → `definition`.
6. **Compound questions** ("Define X. Explain how it works.") → label with the **highest Bloom level** present (application L3 < comparison L4 ordering: definition < explanation < application < comparison). Mark `"form": "compound"`.
7. Yes/no questions are labelled by what justification is expected ("Is TCP more reliable than UDP?" → `comparison`; "Can Bayes' theorem be used to filter spam emails?" → `application`).

## Rewrite frames (used by the Shift tool)
Complete, slot-based question frames that teachers use to ask for each operation. X and Y are concepts taken from the question being rewritten; Z is its subject. The Shift tool keeps only frames that the classifier verifies.

- `definition`: Define X in the context of Z.
- `definition`: What is meant by the term X?
- `explanation`: Explain how X works, with a neat diagram.
- `explanation`: Why is X important in Z?
- `explanation`: Describe the role of X in Y.
- `comparison`: Compare X and Y with suitable examples.
- `comparison`: What are the similarities and differences between X and Y?
- `comparison`: Which is better suited for Z, X or Y? Justify your answer.
- `application`: How can X be used to solve a practical problem in Z?
- `application`: Apply X to a real-world scenario in Z and explain the outcome.
- `application`: Design a simple system that uses X, and list the steps.
- `application`: Given a situation where Y fails, how would you use X to fix it?
- `application`: Use X to work out a numerical example of your choice.
