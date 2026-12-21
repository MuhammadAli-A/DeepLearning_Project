import hashlib
import json
import random
import re
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.nn.utils.rnn import pad_sequence

from model import Detector, normalize, tokens, encode

out = Path("results")
out.mkdir(exist_ok=True)
base = dict(bi=True, dropout=.3, bn=False, aug=True, lr=.001, batch=32,
            optimizer="Adam", decay=0., epochs=10, seed=42)
changes = [dict(aug=False), {}, dict(dropout=.5),
           dict(optimizer="AdamW", lr=.0005, batch=64, decay=.01),
           dict(bi=False), dict(bn=True), dict(decay=.001),
           dict(lr=.0005), dict(batch=64), dict(optimizer="RMSprop"), dict(epochs=3)]
runs = {f"E{i}": base | c for i, c in enumerate(changes, 1)}


def prepare():
    groups = defaultdict(set)
    raw = zipfile.ZipFile("sms.zip").read("SMSSpamCollection").decode().splitlines()
    counts = Counter()
    for line in raw:
        label, _, text = line.partition("\t")
        text = normalize(text)
        if label in ("ham", "spam") and text:
            groups[text].add(int(label == "spam"))
            counts[label] += 1
    rows = [(x, min(y)) for x, y in groups.items() if len(y) == 1]

    def split(data, size):
        return train_test_split(data, test_size=size, random_state=42,
                                stratify=[y for x, y in data])
    train, rest = split(rows, .30)
    val, test = split(rest, .5)
    freq = Counter(t for x, _ in train for t in tokens(x))
    vocab = {t: i for i, (t, _) in enumerate(freq.most_common(7998), 2)}
    rng = random.Random(42)

    def noisy(x):
        positions = [m.start()+1 for m in re.finditer(r"\b[a-z]{4,}\b", x)
                     if x[m.start()+1] != x[m.start()+2]]
        if not positions:
            return x
        i = rng.choice(positions)
        return x[:i]+x[i+1]+x[i]+x[i+2:]

    data = dict(train=train, val=val, test=test)
    for key, rows in list(data.items()):
        data[key+"Noise"] = [(noisy(x), y) for x, y in rows]
    audit = dict(raw=len(raw), valid=counts, conflicts=sum(len(v)>1 for v in groups.values()),
                 invalid=len(raw)-sum(counts.values()), unique=len(groups),
                 sha256=hashlib.sha256(Path("sms.zip").read_bytes()).hexdigest(),
                 frequent=freq.most_common(15), vocabulary=len(freq))
    return data, vocab, audit


def arrays(rows, vocab):
    return [encode(x, vocab) for x, y in rows], torch.tensor([float(y) for x, y in rows])


def batches(data, size, shuffle=False):
    xs, ys = data
    order = sorted(range(len(xs)), key=lambda i: len(xs[i])//5)
    if shuffle:
        random.shuffle(order)
        order.sort(key=lambda i: len(xs[i])//5)
    parts = [order[i:i+size] for i in range(0, len(xs), size)]
    if len(parts[-1]) == 1:
        parts[-2].extend(parts.pop())
    if shuffle:
        random.shuffle(parts)
    for ids in parts:
        yield pad_sequence([xs[i] for i in ids], batch_first=True), ys[ids], ids


@torch.no_grad()
def evaluate(model, data, loss=None):
    model.eval()
    scores = torch.zeros(len(data[0]))
    for x, _, ids in batches(data, 128):
        scores[ids] = model(x)
    y = data[1]
    pred = scores >= 0
    f1 = float(2*(pred*y).sum()/(pred.sum()+y.sum()))
    return scores.sigmoid().numpy(), f1, loss(scores, y).item() if loss else None


def fit(name):
    c = runs[name]
    random.seed(42)  # keep augmentation identical across repeat runs
    torch.manual_seed(c["seed"])
    data, vocab, _ = prepare()
    rows = data["train"]
    weight = len(rows)/sum(y for _, y in rows)-1
    if c["aug"]:
        rows = rows + [b for a, b in zip(rows, data["trainNoise"]) if a != b and random.random()<.5]
    if c["seed"] != 42:
        random.seed(c["seed"])
    train, val, noisy = [arrays(r, vocab) for r in (rows, data["val"], data["valNoise"])]
    model = Detector(**c)
    loss = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight))
    opt = getattr(torch.optim, c["optimizer"])(model.parameters(), lr=c["lr"], weight_decay=c["decay"])
    best, history = float("inf"), []
    for epoch in range(1, c["epochs"]+1):
        model.train()
        total = 0
        for x, y, _ in batches(train, c["batch"], True):
            opt.zero_grad()
            error = loss(model(x), y)
            error.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            total += error.item()*len(y)
        _, clean, valid = evaluate(model, val, loss)
        _, noise, _ = evaluate(model, noisy)
        history.append(dict(epoch=epoch, train=total/len(rows), val=valid, clean=clean, noisy=noise))
        if valid < best:
            best, chosen = valid, epoch
            torch.save(dict(weights=model.state_dict(), config=c, vocab=vocab, run=name,
                            epoch=epoch, pos_weight=weight), out/f"{name}.pt")
        (out/f"{name}.json").write_text(json.dumps(dict(config=c, n=len(rows), chosen=chosen,
                                                       history=history), indent=2))
        if epoch-chosen >= 3:
            break
    return name


if __name__ == "__main__":
    data, _, audit = prepare()
    for key, rows in data.items():
        (out/f"{key}.json").write_text(json.dumps(rows))
    (out/"audit.json").write_text(json.dumps(audit, indent=2))
    with ProcessPoolExecutor(4) as pool:
        print(list(pool.map(fit, runs)))
