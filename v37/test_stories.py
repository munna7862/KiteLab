"""Run with python -m unittest discover -v in v37."""
from collections import Counter
import itertools
import unittest

from stories import BATCH, COLORS, EPOCHS, SEEDS, SPLITS, batches, facts, rows


class Design(unittest.TestCase):
    def test_disjoint(self):
        for a, b in itertools.combinations(SPLITS, 2):
            self.assertTrue(set(facts(a)).isdisjoint(facts(b)))
            self.assertTrue(set(rows(a)).isdisjoint(rows(b)))
        self.assertEqual(len(set().union(*(facts(s) for s in SPLITS))), 36)

    def test_balance_and_answers(self):
        train = {q for q, _ in rows("train")}
        for split in SPLITS:
            self.assertEqual(len(facts(split)), 12)
            for changed in (False, True):
                data = list(rows(split, changed))
                self.assertEqual(len(set(q for q, _ in data)), 216)
                if changed or split != "train":
                    self.assertTrue(train.isdisjoint(q for q, _ in data))
                for position in (0, 1):
                    self.assertEqual(Counter(y for _, y in data[position::2]), dict.fromkeys(range(6), 18))
                for (left, x), (right, y) in zip(data[::2], data[1::2]):
                    self.assertNotEqual(x, y)
                    self.assertEqual(left.split(".")[:2], right.split(".")[:2])
                    for pos, (q, target) in enumerate(((left, x), (right, y))):
                        name, _, _, color, _ = q.split(".")[pos].split()
                        self.assertIn((name, color), facts(split))
                        self.assertIn(name, q.split(".")[-1].rstrip("?").split())
                        self.assertEqual(color, COLORS[target])

    def test_schedules(self):
        for seed in SEEDS:
            for paired in (False, True):
                schedule = list(batches(seed, paired))
                self.assertEqual(len(schedule), 540)
                for batch in schedule:
                    self.assertEqual(len(batch), BATCH)
                    if paired:
                        self.assertTrue(all((i ^ 1) in batch for i in batch))
                for start in range(0, 9 * EPOCHS, 9):
                    self.assertEqual(sorted(sum(schedule[start:start+9], [])), list(range(216)))


class Training(unittest.TestCase):
    def test_token_coverage(self):
        from experiment import vocabulary, encode
        tok, answers = vocabulary()
        known = set(encode(tok, "train")[0].flatten().tolist())
        self.assertTrue(known.issuperset(answers))
        for split in SPLITS[1:]:
            for changed in (False, True):
                ids = encode(tok, split, changed)[0]
                self.assertTrue(known.issuperset(ids.flatten().tolist()))

    def test_init_and_reproduction(self):
        from experiment import vocabulary, encode, initial, fit, torch
        tok, colors = vocabulary()
        data = encode(tok, "train")
        a, b = initial(1, tok), initial(1, tok)
        for x, y in zip(a.parameters(), b.parameters()):
            self.assertTrue(torch.equal(x, y))
        for net in (a, b):
            fit(net, colors, data, 1, True, 2)
        for x, y in zip(a.parameters(), b.parameters()):
            self.assertTrue(torch.equal(x, y))
