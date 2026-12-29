"""Standard-library checks for the committed results and score definitions."""
import json
from pathlib import Path
import unittest

from report import SETS, counts, summarize
from stories import rows


class Results(unittest.TestCase):
    def test_position_controls(self):
        for key in SETS:
            targets = [y for _, y in rows(key.split("_")[0], key.endswith("_reordered"))]
            self.assertEqual(counts(key, targets), (108, 108, 108))
            first = [c for c in targets[::2] for _ in range(2)]
            self.assertEqual(counts(key, first), (108, 0, 0))
            second = [c for c in targets[1::2] for _ in range(2)]
            self.assertEqual(counts(key, second), (0, 108, 0))

    def test_published_table(self):
        root = Path(__file__).parent
        records = json.loads((root / "results.json").read_text())
        table, diffs = summarize(records)
        self.assertIn(table, (root / "README.md").read_text(encoding="utf-8"))
        targets = [y for _, y in rows("final")]
        wins = [sum(r["final"][i:i+2] == targets[i:i+2] for i in range(0, 216, 2))
                for r in records]
        self.assertEqual(diffs, [(wins[i+1] - wins[i])*100/108 for i in (0, 2, 4)])

    def test_reject_invalid_vectors(self):
        for vector in ([], [6]*216, [False]*216):
            with self.assertRaises(ValueError):
                counts("final", vector)
