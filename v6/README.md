# KiteLab V6 · Inside two Transformer blocks

Open index.html directly. No server, downloads or packages are needed. Each visit trains fresh weights from seed 42. The browser can load checkpoint.json or its own V6 exports. Each version has its own file format.

## First experiment

Compare the two attention grids for the same first sentence. Change Maya to Eli. Inspect the extracted facts as well as the attention weights. The strongest individual attention weight alone does not determine the answer.

Follow run in network.js. Two simplified Transformer blocks each use a single self-attention head, residual connections and a 16 → 32 → 16 feed-forward network with tanh. Layer normalization and dropout are omitted. The backward pass runs recorded operations in reverse. update implements Adam.

## Reproduce with Node.js

Run node test.js in this folder. Run node train.js to recreate and overwrite this version’s checkpoint.json. In a Node REPL try

    const K = require('./model')
    const m = K.restore(require('./checkpoint.json'))
    const story = 'Maya has a red kite. Maya has a blue bicycle. Leo has a green kite. Sam has a red kite.'
    K.predict(m, story, 'Who has a red kite?')
    const fresh = K.init()
    K.train(fresh, 1000)
    K.evaluate(fresh)

## What the scores cover

Four distinct person-object pairs are required. The vocabulary has six names, four objects and six colors. Use “Maya has a red kite.” or “Leo owns an orange ball.” with periods. Ask “What color is Maya’s kite?” or “Who has an orange ball?” The parser normalizes articles and verbs and supplies the question type. The retrieval model uses 165 learned parameters. Lookup training excludes color (person ID + object ID) modulo 6 for each person-object pair. Evaluation uses 200 sampled examples per category, with repetition. The five categories are color, single owner, shared owners, missing person-object and missing color-object. Each test requires the exact answer set. The lookup loss sums four binary match losses and one output-field loss.

The components train separately. Every three lookup updates correspond to one encoder update. The encoder has its own data and can see every fact combination. Its 144-case test measures the supported sentence domain. The default run uses 6,000 lookup updates. Test results apply to this controlled task.
