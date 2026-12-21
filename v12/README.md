# KiteLab V12 · Learning to finish a story

Open index.html locally. No server, packages or GPU are required. The page starts with a trained snapshot. Browser edits and training stay in memory unless you save the weights.

## Experiment

Finish a story from its opening words. This model has only trained on statements.

Pretrain on the 130 generated stories in data.js. The target at each position is the next token, including the end marker. No question labels or attention hints are used in this phase. Mean next-token loss over 14 excluded stories fell from 4.765 to 0.433. A low story loss alone does not teach question answering.

## Run in Node

Run node test.js in this folder. Run node train.js to rebuild checkpoint.json and weights.js, replacing the current copies. Training starts from random weights with seed 123. The following commands work in a Node REPL.

    const K = require('./model')
    const m = K.restore(require('./checkpoint.json'))
    const prompt = "Maya has a"
    K.generate(m, prompt)
    K.predict(m, prompt).probs
    K.evaluate(m)
    const fresh = K.init()
    K.train(fresh, 100)
    K.generate(fresh, prompt)

K.train mutates its argument. K.save exports the weights, counters, vocabulary and Adam state. K.restore checks the version and tensor shapes. The browser also accepts the checkpoint file for this version.

## Source map

- data.js creates two-person kite stories with two different colors. Four names and four colors produce 144 ordered stories. The split keeps 14 complete stories out of training, yielding 28 test questions. The vocabulary includes the word bicycle for tokenizer experiments only.
- tokenizer.js maps lowercase text to integers. This version uses character-based byte-pair encoding with 49 learned merge rules.
- network.js implements a decoder with 3 blocks, two heads per block, 16 hidden dimensions, a 32-unit tanh feed-forward layer, residuals, 64 positions and 9568 weights. It includes handwritten backward passes and Adam.
- model.js handles training, prediction and decoding. For supervised question training only, an extra loss guides head 1 in layers 1 and 2. The positions depend on the exact tokenized training template. If you change that template, update example too. Inference gets just the text tokens. It uses no answer labels, parser, match rules or retrieval model.
- lab.js connects the browser controls. weights.js contains the offline snapshot. Each folder is independent.

## How to interpret results

The test suite checks numerical derivatives on a sample from every parameter matrix, causal masking, token round trips, data separation and deterministic resume. Test story completion here. QA hits are a baseline before fine-tuning. The QA panel measures first-token accuracy. These small synthetic examples test a fixed sentence template. General language, different objects, missing owners and arbitrary instructions are outside the training task.

