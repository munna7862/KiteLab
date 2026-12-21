# KiteLab V25 · Local kite assistant

Combine retrieval, ownership updates, evidence checks and a chat interface. A short follow-up with a person inherits the previous object. This is a programmed conversational shortcut. The model sees the expanded question and retrieved statements. The transcript stays in the browser tab and clears when the story changes.

## First experiment

Inspect the expanded question and source numbers. The current file and chat stay in this tab.

Maya has a red kite.
Leo has a blue kite.
Sam has a yellow book.
Ava has a green ball.
Leo gives his kite to David.

What color is Maya's kite? Expected answer — **red**.

## Run locally

Open index.html directly in a browser. It runs inference locally against the exported PyTorch weights. There is no server or API key.

From this folder use the following PowerShell commands with the Python environment in the .venv folder at the repository root.

    $python = '..\.venv\Scripts\python.exe'
    & $python test.py
    & $python ask.py
    & $python compare.py

To create that environment, use Python 3.12 and run python -m venv ..\.venv, then ..\.venv\Scripts\python.exe -m pip install -r requirements.txt. Use python train.py to reproduce the checkpoint. Training replaces model.pt, model.js and model.json in this folder. Run compare.py again to refresh the comparison. The warm start base.pt is a copy of V20.

## Reading order

1. model.py defines training examples, batches, causal attention and the training loss. Each statement becomes a single vector by summing word embeddings. The question is the final input position. The next answer is one token from six colors and ten names.
2. train.py runs CPU training and saves both a PyTorch state dictionary and a browser export. The default checkpoint has 52,656 parameters. This version reuses V21. The new behavior is in the surrounding program.
3. ask.py prepares the facts and runs Python inference. inference.js mirrors those operations in the browser. model.js is data.
4. compare.py replays cases.json from V16. Inspect comparison.json for individual answers. test.py checks the padding mask, causal masking, checkpoint behavior and lesson examples.

## Scope

Use Maya, Leo, Sam, Ava, Eli, Nora, David, John, Lina or Noor. Colors are red, blue, green, yellow, orange and purple. Use one simple possession per sentence. V17–V19 train on kites, V20 adds balls, books and bicycles. V21 adds owner questions. V22 onward recognizes transfers such as “Maya gives her kite to Sam.” Unsupported text may be ignored. Avoid negations, pronouns standing in for names, arbitrary document formats and multi-fact sentences.

The 400 validation examples use a separate seed, with possible overlap in a small synthetic domain. V16 prompts are regression checks. The names marked new in V16 are in this version’s vocabulary. V23–V25 include explicit abstention rules. These scores measure the whole pipeline on the supported patterns.
