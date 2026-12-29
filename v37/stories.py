"""Deterministic V37 fixtures. Only vocabulary is imported from V36."""
import itertools
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v36"))
from data import NAMES, COLORS

PEOPLE = [name.lower() for name in NAMES[:6]]
SPLITS = ("train", "dev", "final")
SEEDS = (1, 2, 3)
BATCH = 24
EPOCHS = 60


def facts(split):
    return [(name, color) for i, name in enumerate(PEOPLE)
            for j, color in enumerate(COLORS)
            if (j - i) % 6 // 2 == SPLITS.index(split)]


def rows(split, reordered=False):
    template = "the kite of {} is what color?" if reordered else "what color is the kite of {}?"
    for a, b in itertools.permutations(facts(split), 2):
        if a[0] == b[0] or a[1] == b[1]:
            continue
        context = "".join(f" {n} has {'an' if c == 'orange' else 'a'} {c} kite." for n, c in (a, b))
        for name, color in (a, b):
            yield context + " " + template.format(name), COLORS.index(color)


def batches(seed, paired):
    rng = random.Random(seed)
    size = len(list(rows("train")))
    for _ in range(EPOCHS):
        order = list(range(size))
        if paired:
            pairs = [order[i:i+2] for i in range(0, size, 2)]
            rng.shuffle(pairs)
            for pair in pairs:
                rng.shuffle(pair)
            order = list(itertools.chain.from_iterable(pairs))
        else:
            rng.shuffle(order)
        for i in range(0, size, BATCH):
            yield order[i:i+BATCH]
