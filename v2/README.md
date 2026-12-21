# KiteLab V2

Open index.html offline. It runs 6,000 CPU updates from seed 42 on each visit. Save weights before closing to preserve experiments. Load weights accepts the V2 checkpoint in this directory or your own V2 export.

## First experiment

1. Switch Maya’s kite to her bicycle in the question. The strongest attention bar should move from the red kite to the blue bicycle.
2. Try Leo’s bicycle. Leo and the bicycle both appear, but never together. Look at the score for the missing option under “How does the model choose a fact?”
3. Change the owner of the blue bicycle to Leo. Ask again. The weights are unchanged.
4. Reset to random weights. Compare the two test counts after 100, 1,100 and 2,100 steps. Early on, guessing unknown often helps one count while hurting the other.

## Run in Node

From the v2 directory, run node test.js to verify the saved model. Run node train.js to regenerate and overwrite only v2/checkpoint.json. No packages are required.

In the Node REPL, try

    const K = require('./model.js')
    const m = K.restore(require('./checkpoint.json'))
    const facts = [[0,0,0],[0,1,1],[1,0,2],[2,2,3]]
    const ask = (person,object) => K.colors[K.predict(m,facts,[person,object]).answer]
    ask(0,0)
    ask(0,1)
    ask(1,1)

The answers are red, blue and unknown. For a fresh run use K.init() and call K.train(model, 1000) on that model. Training mutates the model. Prediction leaves it unchanged.

## Read model.js

- init creates 210 random weights. Two 6 × 8 person tables contribute 96 numbers. Two 4 × 8 object tables contribute 64. A 7 × 7 color table adds 49 and a single learned missing score adds one.
- predict takes four [person, object, color] triples and one [person, object] question. IDs follow the arrays at the top of the file. Each pair must be unique. One person may own several different objects. The duplicate check validates inputs and never selects the answer.
- Each fact gets a person dot product plus an object dot product, divided by sqrt(16). This equals a dot product of concatenated 16-dimensional vectors with the same scaling. Softmax includes a fifth score for missing pairs. The resulting attention weights mix color rows before the final softmax.
- example generates facts with partial matches. For each person and object, color (person ID + object ID) modulo 6 is excluded from all training facts. The label is used only during training and evaluation.
- gradients applies the chain rule separately to the person and object vectors. train subtracts the scaled gradients. Sampling depends on the current step so a saved run resumes reproducibly.
- evaluate measures 600 generated questions about held-out colors and 200 absent pairs, sampled with repetition. test.js also compares every derivative with numerical estimates on two examples and checks every four-pair subset with all objects red.

This version predicts one color or unknown from structured inputs. It does not parse free text, list owners, count objects or track transfers. V1 checkpoints have different shapes and cannot be loaded here.
