import json
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from train import runs, out, arrays, prepare, evaluate, Detector


def policy(y, p, low, high):
    auto = (p < low) | (p >= high)
    return dict(low=float(low), high=float(high), coverage=float(auto.mean()),
                review=float(1-auto.mean()), ham=float(auto[y == 0].mean()),
                spam=float(auto[y == 1].mean()), count=int(auto.sum()),
                error=float(((p[auto] >= high) != y[auto]).mean()) if auto.any() else 1.)


def main():
    data, vocab, _ = prepare()
    for key in ("val", "test"):
        assert not set(x for x, _ in data[key]) & set(x for x, _ in data["train"]+data["trainNoise"])
    assert not set(x for x, _ in data["val"]) & set(x for x, _ in data["test"])
    logs = {k: json.loads((out/f"{k}.json").read_text()) for k in runs}

    def rank(k):
        r = logs[k]
        h = r["history"][r["chosen"]-1]
        return h["clean"]+h["noisy"]

    winner = max(runs, key=rank)
    results = {}
    for k in dict.fromkeys(["E1", "E2", winner]):
        checkpoint = torch.load(out/f"{k}.pt", weights_only=True)
        model = Detector(**runs[k])
        model.load_state_dict(checkpoint["weights"])
        assert checkpoint["vocab"] == vocab
        val = arrays(data["val"], vocab)
        p = evaluate(model, val)[0]
        grid = [policy(val[1].numpy(), p, i/100, j/100)
                for i in range(5, 51, 5) for j in range(50, 96, 5) if i < j]
        selected = min((g for g in grid if g["coverage"] >= .8),
                       key=lambda g: (g["error"], -g["coverage"]))
        limits = [selected["low"], selected["high"]]
        if k == winner:
            torch.save(checkpoint | dict(limits=limits), "spamshield-v1.pt")
        results[k] = dict(validation=selected)
        for key in ("test", "testNoise"):
            test = arrays(data[key], vocab)
            y = test[1].numpy()
            scores = evaluate(model, test)[0]
            pred = scores >= .5
            matrix = confusion_matrix(y, pred)
            tn, fp, fn, tp = matrix.ravel()
            results[k][key] = dict(report=classification_report(y, pred, target_names=["ham","spam"],
                                     output_dict=True, zero_division=0), matrix=matrix.tolist(),
                                     fpr=float(fp/(tn+fp)), error=1-accuracy_score(y,pred),
                                     policy=policy(y, scores, *limits))
    (out/"metrics.json").write_text(json.dumps(dict(winner=winner, results=results), indent=2))
    print(winner, results[winner]["test"])


if __name__ == "__main__":
    main()
