"""CPU only. No weights, tokenizer or training examples read from disk."""
import copy
import json
from pathlib import Path
import resource
import sys
import time

import torch
from stories import BATCH, COLORS, SEEDS, batches, rows
from model import GPT, Tokenizer, prompt, PAD

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
LENGTH = 48


def vocabulary():
    tok = Tokenizer.fit("".join(q for q, _ in rows("train")), size=512)
    ids = [tok.encode(" " + c) for c in COLORS]
    if any(len(row) != 1 for row in ids) or len(set(map(tuple, ids))) != 6:
        raise ValueError("Need six distinct single-token answers")
    return tok, [row[0] for row in ids]


def encode(tok, split, reordered=False):
    prompts, targets = zip(*rows(split, reordered))
    ids = [prompt(tok, q, chat=True) for q in prompts]
    lengths = torch.tensor([len(row) for row in ids])
    if max(lengths) > LENGTH:
        raise ValueError("Context too long")
    padded = [row + [PAD] * (LENGTH - len(row)) for row in ids]
    return torch.tensor(padded), lengths - 1, torch.tensor(targets)


def initial(seed, tok):
    torch.manual_seed(seed)
    return GPT(48, 2, LENGTH, tok.size, True)


def scores(net, colors, data):
    ids, ends, _ = data
    logits = net(ids)[0]
    return logits[torch.arange(len(ids)), ends][:, colors]


def fit(net, colors, data, seed, paired, limit=None):
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003)
    together = 0
    net.train()
    for step, batch in enumerate(batches(seed, paired), 1):
        together += sum((i ^ 1) in batch for i in batch) // 2
        subset = tuple(t[batch] for t in data)
        loss = torch.nn.functional.cross_entropy(scores(net, colors, subset), subset[2])
        if not torch.isfinite(loss):
            raise ValueError("Non-finite loss")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step == limit:
            break
    return together, step


@torch.no_grad()
def predict(net, colors, data):
    net.eval()
    return scores(net, colors, data).argmax(dim=1).tolist()


def benchmark():
    tok, colors = vocabulary()
    net = initial(1, tok)
    data = encode(tok, "train")
    start = time.monotonic()
    fit(net, colors, data, 1, False, 18)
    elapsed = time.monotonic() - start
    print("seconds", elapsed, "projected", elapsed * 180,
          "peak KiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          "parameters", sum(p.numel() for p in net.parameters()), "tokens", tok.size)


def run():
    tok, colors = vocabulary()
    train = encode(tok, "train")
    results = []
    for seed in SEEDS:
        base = initial(seed, tok)
        for paired in (False, True):
            net = copy.deepcopy(base)
            together, steps = fit(net, colors, train, seed, paired)
            record = dict(seed=seed, paired=paired, together=together, steps=steps)
            record["train"] = predict(net, colors, train)
            for split in ("dev", "final"):
                for changed in (False, True):
                    data = encode(tok, split, changed)
                    record[split + ("_reordered" if changed else "")] = predict(net, colors, data)
            results.append(record)
    return results


if __name__ == "__main__":
    if sys.argv[1:] == ["benchmark"]:
        benchmark()
    elif len(sys.argv) == 3 and sys.argv[1] == "run":
        with Path(sys.argv[2]).open("x") as out:
            json.dump(run(), out)
            out.write("\n")
    else:
        sys.exit("Use benchmark or run NEW_RESULTS.json")
