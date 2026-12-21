# V36 plan: Measuring what the model really learned

Status: done on 2026-12-21. Results are in [v36/README.md](../v36/README.md). The plan below is kept as written, except for this note.

What changed along the way: the questions and grading rules were drafted by Claude instead of by hand, and the set grew to ten question types with 210 dev and 210 final questions. The suggested abstain answer and grading rules were used. Training took about 14 minutes in total, because the machine ran four single-threaded runs at a time.

## Goal

V34 and V35 report one exact-match score. V36 breaks that score down by question type, then changes the training data and measures what improves.

The question to answer: **can better training data fix a specific weakness without breaking something else?**

## Baseline: V35 today

Quick probe with greedy decoding on the included weights. None of these questions is in the training set, except the first row.

Question type | Example | Learning | Experimental
---|---|---:|---:
Capitals, training wording | What is the capital of France? | 8/8 | 8/8
Capitals, reworded (4 wordings) | Which city is the capital of France? | 14/32 | 13/32
Possessions, reworded (2 wordings) | Whose boat is it? | 27/40 | 17/40
New object | Leo has a red drum. What color is the drum? | 20/20 | 14/20
New name | Priya has a blue book. Who has the book? | 0/20 | 0/20
New color | Maya has a silver book. What color is the book? | 0/20 | 0/20
Two facts | Maya has a blue book. Ava has a yellow boat. What color is the book? | 13/20 | 6/20
Should abstain | Maya has a blue book. What color is the boat? | 0/20 | 0/20

What this suggests:

- The model picks from the 10 names and 6 colors it was trained on. It does not copy a new word from the question.
- It often ignores which object was asked about. Every training story has only one fact, so it never had to check.
- It has never seen an "I don't know" answer, so it always guesses.

**One training run is not enough evidence.** Retraining the Learning model with two other random seeds moved "Name the capital of ..." from 0/8 to 3/8 both times, with the same data. V36 must compare averages over several seeds.

This probe is a starting point. Its questions were written quickly and have now been seen, so they can be used for development but not for the final score.

## Rules

1. Write and freeze the test questions before training anything.
2. Keep two sets: **dev** to look at while working, and **final** to run once at the end.
3. No final question, new name, new color or new wording may appear in the training data. A test enforces this.
4. Use 3 seeds for every variant. Report the average and the lowest and highest result.
5. Change one thing at a time, and always compare with an unchanged control.
6. Write down the expected result before each experiment.

## Sprints

### Sprint 1: Questions and grader

- You write the questions and grading rules, about 20 dev and 20 final per type.
- Format: one JSON object per line with type, instruction, answer and optional history.
- Boilerplate: a runner that prints a score for each type, and tests for the leak rule and for changes to the frozen final file.
- **Done when:** the runner scores V35, the tests pass, and a deliberately leaked question makes them fail.

### Sprint 2: Fair baseline

- Add a seed option to train.py. The seed is fixed in the code today.
- Train the control (V35 data) with 3 seeds and record dev scores by type.
- **Done when:** the same seed gives the same weights twice, and the normal spread between seeds is known.

### Sprint 3: Data experiments

Variant | Change to the training data | Should improve
---|---|---
A | Several wordings for each question | Reworded questions
B | Many more names and colors | New name, new color
C | Stories with two facts | Two facts
D | Unanswerable questions with the answer "unknown." | Should abstain
E | A to D together | All types

- Use the same number of updates and the same model size for each variant.
- Also check for harm. Variant D could make the model say "unknown." to questions it can answer.
- Cost: the 15 Learning runs take about 9 minutes one after another, based on 35 seconds per run for V35. Larger datasets do not add updates, but longer stories will take somewhat longer.
- **Done when:** every variant has 3 seeds and a table that includes the types that got worse.

### Sprint 4: Final score and lesson

- Run the final set once, on the control and the best variant, for both model sizes.
- Package v36 like the other lessons: README, demo, tests and weights. Add it to VERSIONS.html and the root README.
- Report the final numbers even if they are disappointing.
- **Done when:** a fresh run of the evaluation reproduces the published table.

## Not in scope

- Larger models, new architectures or longer training. If the data changes work, the lesson is clearer without them.
- An AI model as the judge. Answers here are short, so exact rules are enough.

## Decisions for you

1. **The abstain answer.** Suggested: "unknown.", as in V1.
2. **Grading.** Suggested: exact match, plus a second score that ignores capital letters and the final full stop. This separates a wrong answer from a formatting slip.
