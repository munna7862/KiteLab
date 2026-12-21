# Predictions

Written and committed before any V36 training run. The questions were frozen in the same commit.

## Rules fixed in advance

- **Overall score:** the average exact-match rate over nine question types, each with equal weight. The tenth type, exact questions from training, is only a memory check.
- **Best variant:** the highest overall score on the dev questions, averaged over seeds 1, 2 and 3, using the Learning size.
- **Final questions:** scored once, on the control and the best variant, for both sizes.
- **Included model:** seed 1 of the best variant, even if another seed scores higher.
- **Same effort:** every run gets 1,400 updates. Each single change adds exactly 1,000 rows to the 1,450 control rows.

## What I expect on dev, Learning size

Variant | Expected gain | Expected harm
---|---|---
control | None. New names, new colors and unknown stay near 0% | None
wordings | Reworded facts above 85%. Reworded capitals above 70% | Little
words | New colors and names improve from 0%, but stay below 70%. Copying an unfamiliar word piece by piece is hard for a small model | Little
two-facts | Two facts above 85% | Little
unknown | Unknown above 80% | Some needless "unknown." answers, mostly for new names, new colors and new objects
all | Best overall | Slightly below each single variant on its own question type, because the same updates cover more kinds of rows

I am least sure about **words**. The training has 54 extra names and 20 extra colors. That may not be enough to learn a general copying rule.
