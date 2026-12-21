# KiteLab V4 · From sentences to tokens

Open index.html directly. No server, downloads or packages are needed. Each visit trains fresh weights from seed 42. The browser can load checkpoint.json or its own V4 exports. Each version has its own file format.

## First experiment

Try “Who owns the red kite?” and then “What color is Maya’s bicycle?” Watch the question IDs. Try replacing red with pink to see how the vocabulary check behaves.

Read tokenize and parse in model.js. They handle word boundaries, case, punctuation and the supported sentence patterns. These grammar rules are hand-written. The routing and row matching in retrieval.js are learned.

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

The default run uses 6,000 lookup updates. Test results apply to this controlled task.
