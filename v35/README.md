# KiteLab V35 · Your language model workbench

Ask the first question, then try “What color is it?” Compare presets and inspect the context. This small model can invent answers outside its training patterns.

## First experiment

Open index.html for offline generation. Select Learning or Experimental, then try the following prompt.

> Maya has a red kite. Who has the kite?

Fine-tuning starts from V31 with extra two-turn examples. Try “Maya has a red kite. Who has the kite?” then “What color is it?” Use New chat before changing topics. Up to three prior exchanges are supplied within the token limit. System text adds context but was not trained as a privileged instruction channel.

## Included runs

Preset | Parameters | Width | Blocks | Context | Vocabulary | Updates | Test loss | Exact
---|---:|---:|---:|---:|---:|---:|---:|---:
learning | 314,800 | 80 | 3 | 128 | 512 | 1400 | 0.1009 | 112/120
experimental | 1,144,080 | 144 | 4 | 256 | 512 | 1400 | 0.1356 | 112/120

Each model uses four causal attention heads. The context count is in tokens. The source data are small, local teaching examples. They are not a broad factual knowledge base. Errors and invented answers are expected.

## Two ways to run

- Double-click index.html for an offline lab. It uses compact int8 weights with floating-point calculations. Outputs can differ from full precision. The inspector shows attention from the final position of the prompt. Evaluate shows saved PyTorch measurements.
- Double-click Start.cmd for the Python workbench. A server binds to a random loopback port and opens the browser. Keep the terminal open. Press Ctrl+C in that terminal to stop it. The launcher uses the .venv folder at the repository root if it exists, otherwise the python on your PATH. You can also run python serve.py in a Python 3.12 environment after python -m pip install -r requirements.txt.

## Practice training

Select a preset. Under Train, leave the dataset empty to use the lesson data or choose a local UTF-8 file under 500 KB. Use JSONL with one object per line, for example {"instruction":"What is the capital of France?","answer":"Paris."}. Optional history is a list of question and answer pairs. Each full example must fit the context.

Choose a step count, start training and use Pause or Resume as needed. Use saved practice model switches inference to the completed run. Use included model switches back. The active practice slot is overwritten on the next completed practice run for that preset. Temporary resume files may contain your uploaded training text. Training and files remain local.

## Code and commands

Run these from this folder using the Python environment described above.

    python test.py
    python train.py --preset learning --steps 100
    python train.py --preset experimental --steps 200

The default command saves practice weights. Pass --dataset with a file path for custom examples. Use --resume to continue an interrupted checkpoint. To intentionally replace the included demo, run python train.py --preset learning --replace-demo, then python evaluate.py to regenerate scores and browser weights. Reload the page.

- data.py regenerates the source splits. train.txt, valid.txt and test.txt contain the raw corpus. The corresponding JSONL files are the supervised splits. base-*.pt contains V31 weights.
- model.py implements tokenization, the Transformer and greedy or sampled generation.
- train.py implements training and checkpoint restart. model-*.pt contains the included weights. practice-*.pt contains your completed experiment.
- evaluate.py calculates per-token cross-entropy and perplexity. Exact matches include punctuation and use greedy decoding. The training comparison uses 80 samples. All test examples are evaluated.
- serve.py provides local training and streaming inference. No external service is needed.
- test.py checks both checkpoint sizes, tokenizer behavior, causal masking, cached decoding and metrics. It also compares every weight after uninterrupted versus resumed training.

## Interpreting the scores

The evaluation split is disjoint by complete example, but words, templates and some facts recur. Alternate phrasings and failure cases were reviewed during development. Treat the results as lesson checks. A low loss on these examples does not establish general reasoning ability.
