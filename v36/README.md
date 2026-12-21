# KiteLab V36 · Measuring what the model learned

V35 scored 112 out of 120 on its test. That single number hid a lot: all 112 were familiar questions, and all 8 misses were reworded capitals. V36 splits the score into ten question types, changes the training data one piece at a time, and measures what improves and what gets worse.

The model, its size and the number of updates stay the same as in V35. Only the data changes.

## First experiment

Open index.html, then try these prompts with the Learning preset.

> Maya has a red kite. Who owns the kite?

The model never saw "owns" during training. Click New chat, then try "Priya has a red kite. Who owns the kite?". Click New chat again and try "Maya has a red kite. Who owns the boat?". The first uses a new name. The second has no answer in the story. New chat matters because up to three earlier turns are sent along with each question. Open Evaluate to see how often each kind of question works.

## Final results

The final questions were scored once, after every decision was made. Each cell is the average exact match over three training runs, with the lowest and highest run in brackets.

<!-- final table -->

| Question type | learning · control | learning · wordings | experimental · control | experimental · wordings |
|---|---:|---:|---:|---:|
| Exact questions from training | 100% | 100% | 100% | 100% |
| Known wording, new combination | 100% | 100% | 100% | 100% |
| Second question in a chat | 100% | 100% | 100% | 100% |
| Capital, new wording | 33% (19–47) | 88% (81–91) | 25% (16–38) | 75% (59–84) |
| Owner or color, new wording | 53% (50–60) | 98% (95–100) | 47% (45–50) | 100% |
| Name never seen in training | 0% | 0% | 0% | 0% |
| Color never seen in training | 0% | 0% | 0% | 0% |
| Object never seen in training | 53% (45–65) | 75% (70–80) | 20% (15–25) | 77% (60–90) |
| Pick the right one of two facts | 47% (40–50) | 38% (35–45) | 32% (20–40) | 43% (40–50) |
| The story does not say | 0% | 0% | 0% | 0% |
| Overall (without the first row) | 43% (39–47) | 55% (55–56) | 36% | 55% (54–57) |
| Overall, ignoring capitals and full stop | 43% (39–47) | 55% (55–56) | 36% | 55% (54–57) |
| Said “unknown.” when an answer existed | 0% | 0% | 0% | 0% |

<!-- end final table -->

What changed with the **wordings** data:

- Reworded questions improved by 45 to 55 points at both sizes. The new wordings in the final set were never used in training.
- Questions about new objects improved too, from 53% to 75% (Learning) and from 20% to 77% (Experimental).
- New names, new colors and unanswerable questions stayed at 0%. The model still picks a word it knows, and it never says that it does not know.
- Picking the right one of two facts did not clearly change. It fell from 47% to 38% (Learning) and rose from 32% to 43% (Experimental). With 20 questions and three runs, that can be chance.
- The larger model did not beat the smaller one.
- The two overall scores are equal, so capitals and full stops are not the problem. The misses are wrong or garbled answers, such as "Otawa is the capital of Canada."

## Data experiments

These are the dev questions, Learning size. **control** is the V35 data. Each single change adds 1,000 rows to it, and **all** adds the four changes together.

Variant | Rows added to the training data
---|---
wordings | More ways to ask the same questions
words | Stories with 54 more names or 20 more colors
two-facts | Stories about two people
unknown | Questions the story cannot answer, with the answer "unknown."

<!-- dev table -->

| Question type | control | wordings | words | two-facts | unknown | all |
|---|---:|---:|---:|---:|---:|---:|
| Exact questions from training | 100% | 100% | 100% | 100% | 100% | 100% |
| Known wording, new combination | 100% | 100% | 100% | 100% | 85% (75–95) | 68% (60–75) |
| Second question in a chat | 100% | 100% | 100% | 100% | 100% | 100% |
| Capital, new wording | 50% (47–53) | 90% (84–97) | 39% (31–50) | 60% (44–69) | 27% (16–44) | 73% (66–84) |
| Owner or color, new wording | 52% (50–55) | 90% (85–100) | 40% (30–45) | 60% (55–65) | 18% (10–25) | 73% (65–80) |
| Name never seen in training | 0% | 0% | 0% | 0% | 0% | 0% |
| Color never seen in training | 0% | 0% | 0% | 0% | 0% | 0% |
| Object never seen in training | 43% (35–50) | 87% (80–90) | 18% (10–25) | 88% (85–95) | 22% (10–35) | 32% (15–45) |
| Pick the right one of two facts | 35% (25–45) | 40% (30–50) | 40% | 55% (40–75) | 25% (15–35) | 52% (45–60) |
| The story does not say | 0% | 0% | 0% | 0% | 48% (40–55) | 50% (35–60) |
| Overall (without the first row) | 42% (40–44) | 56% (55–58) | 37% (36–38) | 52% (49–55) | 36% (36–37) | 50% (48–51) |
| Overall, ignoring capitals and full stop | 42% (40–44) | 56% (55–58) | 37% (36–38) | 52% (49–55) | 36% (36–37) | 50% (48–51) |
| Said “unknown.” when an answer existed | 0% | 0% | 0% | 0% | 44% (39–46) | 9% (6–10) |

<!-- end dev table -->

What the experiments show:

- **wordings** scored highest and is the variant behind the included models.
- **words** did not teach copying. The model still got every new name and color wrong. It often answered with a similar name from training, such as "Oscar." for Omar, or invented a blend, such as "Pavi." for Priya. Several other question types got worse.
- **two-facts** helped less than expected on its own question type, and the three runs differ widely.
- **unknown** taught the model to say "unknown." too freely. It was right on about half of the unanswerable questions, but said it on 44% of the questions that had an answer.
- **all** did not add the gains together. It even lost ground on familiar questions. A likely reason is that the same 1,400 updates now cover almost four times as many rows. This lesson did not test that.

Of the five data changes, only wordings did what was predicted. "all" was expected to win, and two-facts and unknown were expected to pass 80% on their own question types.

## How the test stays fair

- The questions, the grading rules and the [predictions](PREDICTIONS.md) were committed before any V36 training run.
- Dev and final use different stories, new words and new wordings. Both ask about the same eight capitals. questions.py checks that no variant contains a test question, a test fact about a person, a reserved word or a reserved wording. The first question type is the one exception. It repeats training questions on purpose, to check memory.
- Every variant is trained with seeds 1, 2 and 3. A seed sets the order of the training batches. All runs start from the same V31 weights, so the spread does not cover different starting weights.
- The included models are seed 1, chosen in advance, not the best run.
- experiment.py refuses to score the final questions a second time.
- The 40 familiar and follow-up questions in the final set come word for word from the V35 test, which V35 already answered correctly. They check that nothing was lost. They also add the same 22 points to every final overall score, so compare the scores with each other and not with 100%.
- The control and wordings data never contain "unknown.", so their 0% on questions without an answer was certain in advance. Six of those 20 questions ask for a capital the model was never taught.

An answer is correct only if it matches exactly. A second score ignores capital letters and the final full stop, to separate a wrong answer from a formatting slip.

## Run it

Double-click index.html for the offline lab, or Start.cmd for the Python workbench with training and chat. The launcher uses the .venv folder at the repository root if it exists, otherwise the python on your PATH. From this folder:

    ..\.venv\Scripts\python.exe test.py
    ..\.venv\Scripts\python.exe score.py
    ..\.venv\Scripts\python.exe score.py --show new-name
    ..\.venv\Scripts\python.exe questions.py

score.py grades a checkpoint on the dev questions. After a practice run in the workbench, try score.py practice-learning.pt.

To repeat the published experiments, delete the runs folder if it exists and run experiment.py verify. It trains all 24 models again, four at a time, and compares every answer without changing the results. That took 14 minutes on the laptop used for this lesson and gave 0 different answers. Results can differ slightly with another PyTorch version or processor.

## Files

- questions.py builds, freezes and checks dev.jsonl and final.jsonl. questions.lock.json holds their fingerprints.
- data.py builds the training variants. train-v35.jsonl is the control. train.jsonl is the data behind the included models.
- score.py holds the grading rules.
- experiment.py trains, scores and writes the tables on this page.
- results-dev.json and results-final.json store every answer from every run. test.py recounts the tables from them, and repeats the answers of the two included models.
- model.py is unchanged from V35. train.py adds a seed option. evaluate.py exports the browser weights.
- valid.jsonl and test.jsonl are the V35 splits, kept so losses can be compared.

## Limits

The questions are short templates written by the same author as the training data, 20 or so per type. One question is worth about 5 points in its row, so small differences mean little. The scores describe this toy world. They say nothing about general language ability.
