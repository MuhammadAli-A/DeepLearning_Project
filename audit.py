"""Independently replay saved validation predictions and held-out metrics."""
import json
import random
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from train import Detector, arrays, evaluate, out, prepare, runs
from evaluate import policy


def read(key):
    return json.loads((out/f"{key}.json").read_text())


def check():
    data, vocab, audit = prepare()
    assert json.loads(json.dumps(audit)) == read("audit")
    for k, rows in data.items():
        assert [list(r) for r in rows] == read(k)
    rng = random.Random(42)
    edits = [b for a,b in zip(data["train"],data["trainNoise"]) if a!=b and rng.random()<.5]
    groups = [{x for x,y in data[k]+data[k+"Noise"]} for k in ("train","val","test")]
    print("Cross-split exact matches including all candidate noisy copies",
          [len(groups[i]&groups[j]) for i,j in ((0,1),(0,2),(1,2))])
    assert not {x for x,y in data["train"]+edits} & (groups[1]|groups[2])
    print("Rebuilt raw audit, split manifests and augmentation. Added ham/spam",
          len(edits)-sum(y for _,y in edits),sum(y for _,y in edits))
    metrics = read("metrics")
    bundle = torch.load("spamshield-v1.pt",weights_only=True)
    ranks = {}
    for k,c in runs.items():
        r = read(k)
        ck = torch.load(out/f"{k}.pt",weights_only=True)
        assert r["config"] == ck["config"] == c and ck["vocab"] == vocab
        assert r["n"] == len(data["train"])+c["aug"]*len(edits)
        h = min(r["history"],key=lambda x:x["val"])
        assert h["epoch"] == ck["epoch"] == r["chosen"]
        net = Detector(**c)
        net.load_state_dict(ck["weights"])
        for split, label in [("valNoise","noisy"),("val","clean")]:
            batch = arrays(data[split],vocab)
            p,f1,loss = evaluate(net,batch,torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(ck["pos_weight"])))
            assert np.isclose(f1,h[label])
        assert np.isclose(loss,h["val"])
        ranks[k] = (h["clean"]+h["noisy"])/2
        print(k,"PASS config, checkpoint, validation loss and both F1 scores",round(ranks[k],5))
        if k not in metrics["results"]:
            continue
        record = metrics["results"][k]
        grid = [policy(batch[1].numpy(),p,i/100,j/100) for i in range(5,51,5)
                for j in range(50,96,5) if i < j]
        best = min((g for g in grid if g["coverage"]>=.8),key=lambda g:(g["error"],-g["coverage"]))
        assert best == record["validation"]
        limits = [best["low"],best["high"]]
        if k == bundle["run"]:
            assert limits == bundle["limits"] and bundle["vocab"] == vocab and bundle["config"] == c
            assert all(torch.equal(t,bundle["weights"][n]) for n,t in ck["weights"].items())
        for split in ("test","testNoise"):
            test = arrays(data[split],vocab)
            scores = evaluate(net,test)[0]
            y = test[1].numpy()
            m = record[split]
            assert confusion_matrix(y,scores>=.5).tolist() == m["matrix"]
            assert classification_report(y,scores>=.5,target_names=["ham","spam"],output_dict=True) == m["report"]
            assert policy(y,scores,*limits) == m["policy"]
        print(k,"PASS validation policy, clean/noisy reports and matrices")
    assert max(ranks,key=ranks.get) == metrics["winner"] == bundle["run"]
    print("PASS deployed bundle matches validation winner",bundle["run"])


if __name__ == "__main__":
    check()
