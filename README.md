# KiteLab

Learn how language models work by building one in 36 small steps. V1 is a single attention head with 153 numbers that answers "What color is Maya's kite?". V35 is a GPT-style chat model with up to 1.1 million parameters that you can train on your own CPU. V36 measures what that model really learned.

Every model here was trained from random weights on small datasets made for these lessons. The lessons run locally, with no API key and no pretrained downloads.

## Start here

1. Clone or download this repository.
2. Open **VERSIONS.html** in a browser. It is a searchable guide to every version, with a first experiment for each. GitHub shows only its source code, so open your local copy.
3. Pick a version and open its **index.html**. The browser demos work offline with nothing to install.

Short of time? Try V1, [V8](v8/README.md), [V13](v13/README.md), [V28](v28/README.md), [V35](v35/README.md) and [V36](v36/README.md).

## The lessons

Versions | What you learn | Built with
---|---|---
V1 (this folder) to [V4](v4/README.md) | Attention as fact lookup, then turning text into tokens | JavaScript
[V5](v5/README.md) to [V7](v7/README.md) | Transformer encoder layers, then a decoder that writes a sentence | JavaScript
[V8](v8/README.md) to [V11](v11/README.md) | A mini GPT, multi-head attention, more depth and subword tokens | JavaScript
[V12](v12/README.md) to [V16](v16/README.md) | Pretraining, fine-tuning, sampling, chat and a benchmark | JavaScript
[V17](v17/README.md) to [V21](v21/README.md) | Bigger models, variable-length input and instruction tuning | PyTorch
[V22](v22/README.md) to [V25](v25/README.md) | Ownership transfers, abstaining, retrieval and a small assistant | V21 weights plus programmed features
[V26](v26/README.md) to [V31](v31/README.md) | Raw text, byte-pair encoding, RoPE, RMSNorm, SwiGLU and scaling | PyTorch
[V32](v32/README.md) to [V35](v35/README.md) | Instruction tuning, KV cache, int8, evaluation and local chat | PyTorch
[V36](v36/README.md) | Scoring by question type and testing changes to the training data | PyTorch

Each version has its own folder with a README, model code, trained weights, tests and a demo. V1 lives in this folder.

## Run the code

V1 to V16 need only Node.js. From a version's folder:

    node test.js

V17 to V36 use Python 3.12 and PyTorch. All of them share one environment in the .venv folder. Create it once from this folder, using PowerShell on Windows:

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r v35\requirements.txt

Then test any lesson from its own folder:

    cd v35
    ..\.venv\Scripts\python.exe test.py

V26 to V36 also have a live workbench for training and chat. On Windows, double-click **Start.cmd** in the lesson's folder.

## What to expect

These are teaching models. They know a few names, colors and objects, and they can invent answers outside their training patterns. The test data is separate from the training data, but words, templates and some facts recur, so the scores are lesson checks and not evidence of general language ability.

Bigger is not always better here. In V35, both sizes answer 112 of 120 test examples exactly, and the smaller model has the lower test loss (0.101 against 0.136).

# V1: First attention model

Train a tiny question-answering model on your CPU. Open **index.html** in a browser. The included files run offline with no dependencies. Opening the page trains 2,000 updates from a fixed random seed. Nothing is sent anywhere.

## First experiment

1. Ask about Maya. Swap the first two colors. Notice how the answer changes even though the name stays the same.
2. Ask about someone absent. The fourth attention slot represents missing information.
3. Reset to random weights. Train 100 steps at a time. Watch the attention bars and the average loss. A lower loss means more probability went to correct answers.
4. Save your weights, reset, and reload the JSON. Try the same questions again. The page starts fresh on each visit.

The input is limited to three statements of the form "Maya has a red kite." with three distinct names. The question selects one of six names. The program knows the grammar. The model learns which fact to attend to and how to map its color to one of seven answers. It is a small attention network with no pretrained weights, language decoder or general reading ability.

## Read the code in this order

- **model.js** / **example** generates three facts, a question and its answer key. During training each person is excluded from one color. For example, Maya never owns red in the training set.
- **init** creates 153 random numbers. A 6 by 8 question table, 7 by 8 key table and 7 by 7 value table hold everything this model can learn.
- **predict** takes only facts and a question. It computes a dot product per slot, divides by the square root of 8, applies softmax and mixes the four value vectors. A second softmax converts the seven answer scores into probabilities.
- **loss**, **gradients** and **update** implement cross-entropy and stochastic gradient descent by hand. The answer key enters during learning. It is never passed into prediction.
- **evaluate** reuses a fixed synthetic test with 600 unseen target pairings sampled with repetition and 200 missing-name queries. There are six distinct held-out pairings. These are narrow tests of the generated rules. They do not measure general language ability.
- **index.html** connects the network to the editor and browser file controls.

## Reproduce with Node.js

From this directory run the following commands. No package installation is needed.

    node train.js
    node test.js

The first command overwrites checkpoint.json with the reproducible 2,000-step model. The second checks training exclusions, prediction behavior, saving and resuming, and compares all 153 derivatives with finite differences on one example.

## Next experiment

Change the number of training steps in the browser, then compare the missing-name score to the unseen-pair score. Which is learned first? Try changing the learning rate in model.js on a new Git branch. Run train.js before test.js, and keep the original checkpoint in Git so you can return to it.

## License

[MIT](LICENSE)
