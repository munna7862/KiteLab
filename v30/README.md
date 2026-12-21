# KiteLab V30 · How much does size buy?

Compare the two presets on identical data and inspect their loss, training time and parameter counts. The larger model also has a longer context.

## First experiment

Open index.html for offline generation. Select Learning or Experimental, then try the following prompt.

> Ava has a

The two models see the same training text and targets. Compare validation loss and wall time. Width, depth and context change together, so this comparison cannot isolate one architectural cause.

## Included runs

Preset | Parameters | Width | Blocks | Context | Vocabulary | Updates | Test loss | Exact
---|---:|---:|---:|---:|---:|---:|---:|---:
learning | 287,440 | 80 | 3 | 128 | 341 | 200 | 0.8614 | —
experimental | 1,094,832 | 144 | 4 | 256 | 341 | 200 | 0.8626 | —

Each model uses four causal attention heads. The context count is in tokens. The source data are small, local teaching examples. They are not a broad factual knowledge base. Errors and invented answers are expected.

## Two ways to run

- Double-click index.html for an offline lab. It uses compact int8 weights with floating-point calculations. Outputs can differ from full precision. The inspector shows attention from the final position of the prompt. Evaluate shows saved PyTorch measurements.
- Double-click Start.cmd for the Python workbench. A server binds to a random loopback port and opens the browser. Keep the terminal open. Press Ctrl+C in that terminal to stop it. The launcher uses the .venv folder at the repository root if it exists, otherwise the python on your PATH. You can also run python serve.py in a Python 3.12 environment after python -m pip install -r requirements.txt.

## Practice training

Select a preset. Under Train, leave the dataset empty to use the lesson data or choose a local UTF-8 file under 500 KB. Use a plain text file with one document per line. The tokenizer is fitted on your training text.

Choose a step count, start training and use Pause or Resume as needed. Use saved practice model switches inference to the completed run. Use included model switches back. The active practice slot is overwritten on the next completed practice run for that preset. Temporary resume files may contain your uploaded training text. Training and files remain local.

## Code and commands

Run these from this folder using the Python environment described above.

    python test.py
    python train.py --preset learning --steps 100
    python train.py --preset experimental --steps 200

The default command saves practice weights. Pass --dataset with a file path for custom examples. Use --resume to continue an interrupted checkpoint. To intentionally replace the included demo, run python train.py --preset learning --replace-demo, then python evaluate.py to regenerate scores and browser weights. Reload the page.

- data.py regenerates the source splits. train.txt, valid.txt and test.txt contain the raw corpus. 
- model.py implements tokenization, the Transformer and greedy or sampled generation.
- train.py implements training and checkpoint restart. model-*.pt contains the included weights. practice-*.pt contains your completed experiment.
- evaluate.py calculates per-token cross-entropy and perplexity. The sampled continuations are illustrative. The test loss covers the full split.
- serve.py provides local training and streaming inference. No external service is needed.
- test.py checks both checkpoint sizes, tokenizer behavior, causal masking, cached decoding and metrics. It also compares every weight after uninterrupted versus resumed training.

## Interpreting the scores

The evaluation split is disjoint by complete example, but words, templates and some facts recur. Alternate phrasings and failure cases were reviewed during development. Treat the results as lesson checks. A low loss on these examples does not establish general reasoning ability.
