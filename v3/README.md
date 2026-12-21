# KiteLab V3 · Who has the red kite?

Open index.html directly. No server, downloads or packages are needed. Each visit trains fresh weights from seed 42. The browser can load checkpoint.json or its own V3 exports. Each version has its own file format.

## First experiment

Use the dropdowns to ask Who has a red kite? Expect Maya and Sam. Switch the question to What color is Maya’s bicycle? Expect blue. Give Leo a red kite as well. All three names should appear.

In model.js start with predict. A learned gate mixes person and color scores. A second gate chooses which column to return. Each row has an independent sigmoid match probability, so more than one row can qualify. Rows below 50% are ignored. No matches gives unknown.

The question is [type, lookup ID, object ID]. Type 0 asks for a color. Type 1 asks for owners. The teacher supplies per-row labels and the desired output field during training. The type ID is provided explicitly.

## Reproduce with Node.js

Run node test.js in this folder. Run node train.js to recreate and overwrite this version’s checkpoint.json. In a Node REPL try

    const K = require('./model')
    const m = K.restore(require('./checkpoint.json'))
    const facts = [[0,0,0],[0,1,1],[1,0,2],[2,0,0]]
    K.predict(m, facts, [1,0,0])
    const fresh = K.init()
    K.train(fresh, 1000)
    K.evaluate(fresh)

## What the scores cover

Four distinct person-object pairs are required. The vocabulary has six names, four objects and six colors. The retrieval model uses 165 learned parameters. Lookup training excludes color (person ID + object ID) modulo 6 for each person-object pair. Evaluation uses 200 sampled examples per category, with repetition. The five categories are color, single owner, shared owners, missing person-object and missing color-object. Each test requires the exact answer set. The lookup loss sums four binary match losses and one output-field loss.

The default run uses 6,000 lookup updates. Test results apply to this controlled task.
