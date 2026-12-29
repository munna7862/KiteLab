"""Exploratory recount after scoring. No additional model calls."""
import json
from pathlib import Path
from stories import COLORS, facts, rows

if __name__ == "__main__":
    records = json.loads(Path(__file__).with_name("results.json").read_text())
    seen = set(facts("train"))
    for arm in (False, True):
        for key in ("final", "final_reordered"):
            counts = []
            for record in records:
                if record["paired"] != arm:
                    continue
                total = 0
                for i, ((question, _), prediction) in enumerate(
                        zip(rows("final", key.endswith("_reordered")), record[key])):
                    name = question.split(".")[i % 2].split()[0]
                    total += (name, COLORS[prediction]) in seen
                counts.append(total)
            print("paired" if arm else "shuffle", key, counts, sum(counts), "/ 648")
