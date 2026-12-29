# KiteLab V37 · Can the model follow a change of question?

> Maya has a purple kite. Leo has a red kite. What color is the kite of Maya?  
> Maya has a purple kite. Leo has a red kite. What color is the kite of Leo?

Only the question changes. A model that always picks the first color gets half the questions right and **zero stories entirely right**. Try predicting what happens if each optimizer step sees both questions together.

## Result

Pairing questions did not improve the registered outcome. Both schedules got both answers right on just **1 of 324** final story presentations with familiar wording. The paired changes for seeds 1, 2 and 3 were **0, −0.926 and +0.926 percentage points**. Mean change was **0 points**. All six runs answered every training question correctly.

Each cell below counts correct first-person queries / correct second-person queries / stories with both correct. Each count is out of 108. “Alt” reorders the same words. The third column counts story pairs that shared a batch over 60 epochs.

| Seed | Schedule | Paired /6480 | Train | Dev | Dev alt | Final | Final alt |
|---|---|---|---|---|---|---|---|
| 1 | shuffle | 690 | 108/108/108 | 2/4/0 | 32/38/1 | 7/9/0 | 39/45/2 |
| 1 | paired | 6480 | 108/108/108 | 4/1/0 | 42/31/1 | 6/6/0 | 33/20/4 |
| 2 | shuffle | 710 | 108/108/108 | 1/6/0 | 41/36/3 | 12/13/1 | 45/46/8 |
| 2 | paired | 6480 | 108/108/108 | 3/1/0 | 28/20/0 | 5/3/0 | 35/23/0 |
| 3 | shuffle | 680 | 108/108/108 | 8/9/0 | 30/19/0 | 0/2/0 | 36/32/4 |
| 3 | paired | 6480 | 108/108/108 | 2/3/0 | 33/26/3 | 9/5/1 | 29/30/1 |

On individual final questions the shuffled and paired schedules scored 43/648 (6.6%) and 34/648 (5.2%). Reordering the question yielded 243/648 (37.5%) and 170/648 (26.2%). Even those higher scores fall below simply choosing the first visible color (50%). Six-way random guessing averages 16.7%. The reordered both-correct counts were 14/324 and 5/324.

### A clue to the failures

After scoring, we asked how often the predicted color was one of the two colors previously associated with the queried name in training. On familiar final wording this happened 555/648 times for shuffle and 580/648 for paired. By construction those two colors are always wrong on the held-out facts. This exploratory observation is consistent with reliance on name associations. It cannot identify an internal mechanism. Run `python associations.py` to recount from the same predictions.

## What changed from V36?

[V36](../v36/README.md) already succeeded on familiar questions with new combinations. Here each story contains two different people and colors. Both facts are held out together. All names and colors are familiar. Read the [registered plan](PLAN.md) for the split, controls and prediction.

We import only the vocabulary lists and model code from V36. The smaller 87,120-parameter GPT starts from scratch. A byte BPE tokenizer fitted on training prompts has 329 tokens. Each answer is one leading-space color token. The model chooses among six logits at the assistant marker. The prompts are lowercase and every training example occurs once per epoch in each arm. Pairing also changes batch diversity and ordering. These data do not isolate their separate effects.

These are six-way choices, with no free generation, unseen words or abstention. The single cyclic split makes the training associations systematically misleading. There are only 54 unordered final stories, shared across seeds and wording conditions. Three seeds give a descriptive comparison. No tuning used dev or final results.

## Reproduce on Linux CPU

Use Python 3.12 with the CPU build of torch 2.8.0 and numpy 2.2.6 as in the V36 requirements. Work from this directory with the sibling v36 folder intact.

```sh
python report.py
python associations.py
python -m unittest test_stories.Design test_report
python -m unittest discover -v
python experiment.py benchmark
timeout 1200 python experiment.py run repeat.json
python report.py repeat.json
cmp results.json repeat.json
```

The first three commands need only the standard library. The full tests check token coverage, matched initialization and deterministic short runs. The experiment refuses to overwrite an existing results file. Every prediction is a zero-based index into V36 COLORS, in stories.rows order. Different processors or library versions can produce different results.

The 18-step training-only benchmark took 2.33 seconds and peaked at 374,360 KiB including optimizer setup. The six fits and evaluation took 150.34 seconds and peaked at 418,120 KiB on an AMD EPYC 7763 cloud CPU with one Torch thread. Each model trained for 540 updates. Code was frozen at 13f1225 before the single scoring run.
