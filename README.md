# Kite Lab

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
