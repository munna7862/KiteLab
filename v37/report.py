"""Recount all predictions with the standard library, without fitting."""
import json
from pathlib import Path
import statistics
import sys

from stories import COLORS, SEEDS, batches, rows

SETS = ("train", "dev", "dev_reordered", "final", "final_reordered")


def counts(key, predictions):
    expected = [y for _, y in rows(key.split("_")[0], key.endswith("_reordered"))]
    if len(predictions) != len(expected) or not all(
            type(x) is int and 0 <= x < len(COLORS) for x in predictions):
        raise ValueError("Invalid prediction vector")
    hits = [p == y for p, y in zip(predictions, expected)]
    first, second = hits[::2], hits[1::2]
    return sum(first), sum(second), sum(a and b for a, b in zip(first, second))


def summarize(records):
    if [(r["seed"], r["paired"]) for r in records] != [
            (s, p) for s in SEEDS for p in (False, True)]:
        raise ValueError("Missing or reordered fits")
    for r in records:
        schedule = list(batches(r["seed"], r["paired"]))
        together = sum((i ^ 1) in batch for batch in schedule for i in batch) // 2
        if r["steps"] != len(schedule) or r["together"] != together:
            raise ValueError("Schedule mismatch")
    lines = ["| Seed | Schedule | Paired /6480 | Train | Dev | Dev alt | Final | Final alt |",
             "|---|---|---|---|---|---|---|---|"]
    both = []
    for r in records:
        cells = [counts(k, r[k]) for k in SETS]
        both.append(cells[3][2])
        arm = "paired" if r["paired"] else "shuffle"
        scores = " | ".join("/".join(map(str, c)) for c in cells)
        lines.append(f"| {r['seed']} | {arm} | {r['together']} | {scores} |")
    diffs = [(b - a) * 100 / 108 for a, b in zip(both[::2], both[1::2])]
    return "\n".join(lines), diffs


if __name__ == "__main__":
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("results.json")
    table, changes = summarize(json.loads(source.read_text()))
    print(table)
    print("Paired differences (percentage points):", changes, "mean", statistics.mean(changes))
