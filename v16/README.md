# KiteLab V16 · V15 benchmark

V16 replays V15 and separates wrong answers from tokenization and length errors. It trains no model. All 14 held-out stories yield two questions each. The seven other groups contain 100 trials each, including possible repeated transformations. The fixed missing/conflict convention is unknown.

## Run

Open index.html to inspect results. Run node benchmark.js to regenerate results.js and results.json using the sibling v15 folder. Run node test.js to check the saved results.

## Findings

V15 answered 28/28 held-out questions and 100/100 reordered questions correctly. Accuracy fell to 10/100 on changed names, 35/100 on changed phrasing and 15/100 on four facts. It abstained on 0/100 missing and 0/100 contradictory cases. Twenty-five new-name trials failed tokenization.

These results motivated a broader name vocabulary, variable-length masks, alternate instructions and explicit evidence checks. The two V17 sizes tied at 400/400, so V18 onward uses the smaller model. V18 removed attention labels without a drop on this sample.
