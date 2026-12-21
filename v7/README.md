# KiteLab V7 · One token at a time

Open index.html directly. No server, downloads or packages are needed. Each visit trains fresh weights from seed 42. The browser can load checkpoint.json or its own V7 exports. Each version has its own file format.

## First experiment

Ask “Who has a red kite?” Click Replay, then Next token through the end marker. Change Leo’s kite from green to red and compare the generated owner list. Ask about a missing item and compare retrieval with generation.

Read prefix, trainDecoder and generate in model.js. The two-block encoder and the lookup network supply up to four answer tokens. A separate one-layer causal self-attention decoder receives those slots and a start token. Training supplies the previous correct tokens. Inference feeds back the highest-probability token until the end marker or the 11-token cap. Replay reveals a generation that has already run.

The decoder learns a fixed short answer format over 63 possible answer sets, including unknown. Its test checks exact reproduction of that finite training domain. It does not measure open-ended language generation.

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

The components train separately. Every three lookup updates correspond to one encoder update. The encoder has its own data and can see every fact combination. Its 144-case test measures the supported sentence domain. Every two lookup updates correspond to one decoder update. The decoder trains on the possible answer sets. The default run uses 6,000 lookup updates. Test results apply to this controlled task.
