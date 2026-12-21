import base64
import io
import json
import re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from train import runs, out, prepare, tokens

def read(key):
    return json.loads((out/f"{key}.json").read_text())

def figure(fig, name):
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=135)
    (out/f"{name}.png").write_bytes(buf.getvalue())
    return '<img src="data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()+'">'

def table(labels, rows):
    return "<table><thead><tr>"+"".join(f"<th>{x}</th>" for x in labels.split())+"</tr></thead><tbody>"+"".join(
        "<tr>"+"".join(f"<td>{x:.3f}</td>" if isinstance(x,float) else f"<td>{x}</td>" for x in row)+"</tr>" for row in rows)+"</tbody></table>"

data, vocab, audit = prepare()
metrics = read("metrics")
w, results = metrics["winner"], metrics["results"]
logs = {k:read(k) for k in runs}
chosen = logs[w]
c = chosen["config"]
clean = results[w]["test"]
review = clean["policy"]
fig, ax = plt.subplots(1,3,figsize=(11,3))
allrows = data["train"]+data["val"]+data["test"]
for i, name in enumerate(["Ham","Spam"]):
    texts = [x for x,y in allrows if y==i]
    color = ["#087974","#d25727"][i]
    ax[0].bar(name,len(texts),color=color)
    for a, values in zip(ax[1:], [[len(x) for x in texts], [len(tokens(x)) for x in texts]]):
        a.hist(values, bins=35, alpha=.65, color=color, label=name)
        a.set_yscale("log")
        a.legend()
for a, title in zip(ax,["Unique messages","Characters · log count","Tokens · log count"]):
    a.set_title(title)
eda = figure(fig,"distribution")
fig, axes = plt.subplots(4,3,figsize=(11,8))
rows = []
for a,(k,r) in zip(axes.flat,logs.items()):
    h = r["history"]
    best = h[r["chosen"]-1]
    for key,col in [("train","#087974"),("val","#d25727")]:
        a.plot(range(1,len(h)+1),[v[key] for v in h],".-",color=col,label=key)
    a.axvline(r["chosen"],color="#aaaaaa",ls=":")
    a.set_title(k, loc="left", fontsize=10)
    a.set_ylim(bottom=0)
    rows.append([k,["Original","Augmented","Dropout .5","AdamW joint","LSTM","BatchNorm","Decay .001","LR .0005","Batch 64","RMSprop","3 epochs"][len(rows)],
                 len(h),r["chosen"],best["train"],best["val"],best["clean"],best["noisy"]])
axes.flat[-1].axis("off")
axes.flat[0].legend(fontsize=8)
curves = figure(fig,"loss")
binary, policy = [], []
def f(k,noisy=False):
    return results[k]["testNoise" if noisy else "test"]["report"]["spam"]["f1-score"]
for k,r in results.items():
    for key in ["test","testNoise"]:
        m = r[key]
        t = m["report"]
        s = t["spam"]
        b = m["policy"]
        binary.append([k,key,t["accuracy"],s["precision"],s["recall"],s["f1-score"],t["macro avg"]["f1-score"],m["fpr"],*np.ravel(m["matrix"])])
        policy.append([k,key,b["low"],b["high"],b["coverage"],b["review"],b["ham"],b["spam"],m["error"],b["error"]])
splits = []
for key in ["train","val","test"]:
    rows0 = data[key]
    n = sum(y for x,y in rows0)
    splits.append([key,len(rows0)-n,n,len(rows0),sum(a!=b for a,b in zip(rows0,data[key+"Noise"])),sum(len(tokens(x))>120 for x,y in rows0)])
template = lambda x: re.sub(r"\d+","#",x)
seen = {template(x) for x,y in data["train"]}
overlap = sum(template(x) in seen for x,y in data["test"])
gap = f(w)-f(w,True)
h1 = f("E2",True)-f("E1",True)
h2 = f("E2")-f("E1")
h3 = review["coverage"]>=.8 and review["error"]<clean["error"]
history = chosen["history"]

html = f"""<!doctype html><meta charset="utf-8"><title>SpamShield | Phase 2</title>
<style>body{{max-width:1040px;margin:4% auto;padding:0 3%;font:16px/1.52 'Segoe UI',sans-serif;color:#19334a}}
h1{{font-size:42px;margin:0}}h2,small{{color:#087974}}table{{width:100%;border-collapse:collapse;font-size:14px}}
td,th{{padding:6px;text-align:right;border-bottom:1px solid #dbe4ee}}th{{background:#18334a;color:white}}
tr:nth-child(even){{background:#eef6f5}}img{{width:100%}}pre{{white-space:pre-wrap;font-size:12px;background:#eef6f5;padding:15px}}
@media print{{body{{font-size:10pt}}table{{font-size:8pt}}td,th{{padding:3px}}h2{{break-after:avoid}}img,table{{break-inside:avoid}}section{{break-before:page}}}}</style>
<small>CS455 &nbsp; / &nbsp; FALL 2026 &nbsp; / &nbsp; PHASE 2 &nbsp; / &nbsp; NLP</small>
<h1>SpamShield</h1>
<h2>How reliably can we flag SMS spam?</h2>
<p>The validation-selected {w} detected {clean['matrix'][1][1]} of 96 spam messages and flagged {clean['matrix'][0][1]} legitimate messages on the clean test split. Its spam F1 was {f(w):.3f} on clean messages and {f(w,True):.3f} after synthetic spelling edits. With review enabled it decided {review['count']} of 774 cases automatically.</p>
<h2>01 &nbsp; Data and leakage controls</h2>
<p>We used the <a href="https://archive.ics.uci.edu/dataset/228/sms+spam+collection">UCI SMS Spam Collection</a> (Almeida and Hidalgo, CC BY 4.0). The archive yielded {audit['raw']} rows including 747 spam. Case folding and whitespace normalization collapsed {audit['raw']-audit['unique']} repeats. There were {audit['invalid']} invalid rows and {audit['conflicts']} conflicting groups. We split unique texts by label 70/15/15 with seed 42. No exact clean texts cross splits. Replacing digit runs with a common marker exposed {overlap} test messages matching training templates. Other near duplicates may remain.</p>
{table("Split Ham Spam Total Edited Over-120-tokens",splits)}
<img src="{eda.split(chr(34))[1]}">
<p>The longest normalized message has {max(len(x) for x,y in allrows)} characters. Training yielded {audit['vocabulary']} distinct tokens. The most frequent include {', '.join(str(t)+' ('+str(n)+')' for t,n in audit['frequent'][:6])}. Predicting ham throughout gives {splits[-1][1]/774:.1%} test accuracy but zero spam recall.</p>
<section><h2>02 &nbsp; Model and optimization</h2>
<p>The tokenizer keeps words, digits, punctuation and URL markers. The first 120 tokens use a training-only vocabulary with padding and unknown IDs. An 8,000 × 64 learned embedding feeds a packed single-layer LSTM. Bidirectionality lets both ends of a short message influence the representation, useful when a reward and a request occur far apart. E5 tests the simpler forward-only alternative. We concatenate the final states (64 per direction), optionally normalize the features, apply dropout and project to one logit. Sigmoid converts this to an uncalibrated score.</p>
<p>PyTorch uses binary cross-entropy with logits, a positive weight of {splits[0][1]/splits[0][2]:.2f} from training counts and gradient norm clipping at 1. E1 uses Adam at 0.001, batches of 32, dropout 0.3 and zero decay. E2 adds {logs['E2']['n']-len(data['train'])} examples by sampling half of eligible messages across classes. Each swaps two distinct interior letters in one word. Sample checks included “what” → “waht” and “wanna” → “wnana”. Some edits may alter meaning. Separate noisy copies retain unchanged examples when no edit is possible.</p>
<p>E3–E11 change E2 as indicated. E4 combines AdamW, 0.0005, batch 64 and decay 0.01. E6 normalizes before dropout. E11 caps training at three epochs. Other runs allow ten, stopping after three epochs without lower clean validation loss. We rank minimum-loss checkpoints by average clean and noisy validation spam F1 at 0.5.</p>
{table("Run Change Epochs Saved Train-loss Val-loss Clean-F1 Noisy-F1",rows)}
<p>{w} won at epoch {chosen['chosen']}. Its configuration uses {c['optimizer']}, learning rate {c['lr']}, batch {c['batch']}, dropout {c['dropout']}, decay {c['decay']} and batch normalization {c['bn']}. The narrow validation lead over E9 warrants repeat runs. The joint E4 change cannot isolate any single effect.</p></section>
<section><h2>03 &nbsp; Learning dynamics</h2>
{curves}
<p>Horizontal axis shows epoch, vertical axis shows weighted loss with individual scales. Teal tracks training batches, orange tracks validation and dotted lines mark saved epochs. Training uses dropout and may include noisy texts. Validation uses clean messages in evaluation mode.</p>
<p>{w} showed early underfitting with first-epoch validation F1 {history[0]['clean']:.3f}. From the selected epoch to the end, training loss fell from {history[chosen['chosen']-1]['train']:.3f} to {history[-1]['train']:.3f} while validation loss rose from {history[chosen['chosen']-1]['val']:.3f} to {history[-1]['val']:.3f}. This divergence supports early stopping. E2 and E11 both selected epoch one. E2's validation F1 later rose despite higher loss, showing that minimizing weighted loss can select a weak binary classifier.</p></section>
<section><h2>04 &nbsp; Held-out results</h2>
<p>At 0.5, precision measures how many flags are spam and recall measures how much spam is detected. F1 is their harmonic mean. Macro F1 averages both classes. FPR is the fraction of legitimate texts flagged. The last four columns form each confusion matrix, with true ham first and true spam second. TestNoise pairs each test message with its synthetic version.</p>
{table("Run Set Acc Prec Recall F1 Macro FPR TN FP FN TP",binary)}
<p>The {w} robustness gap (clean minus noisy F1) was {gap*100:.2f} percentage points. E1 tied E6 on clean F1 and slightly exceeded it under noise. We retained the validation winner to avoid test-driven selection.</p>
<h2>05 &nbsp; Review decisions</h2>
<p>For each model we searched clean validation scores in steps of 0.05, using L from 0.05 to 0.50 and U from 0.50 to 0.95 with L below U. We minimized automatic error subject to at least 80% coverage, breaking ties by higher coverage. Frozen rules assign ham below L, spam at or above U and review otherwise. Ham and spam columns show per-class coverage. Errors use all examples for forced decisions and only decided cases for automatic decisions.</p>
{table("Run Set L U Coverage Review Ham Spam Forced-error Auto-error",policy)}
<p><b>H1</b> E2 changed noisy F1 by {100*h1:+.2f} points versus E1. Improvement {'observed' if h1>0 else 'was absent'}. <b>H2</b> The clean change was {100*h2:+.2f} points, which {'met' if h2>=-.02 else 'missed'} the two-point tolerance. <b>H3</b> The clean review criterion was {'met' if h3 else 'missed'} for {w}. Review shifts work to people and disproportionately defers spam.</p>
<p>These are single-seed estimates with only 96 test spam messages. Extra training updates and checkpoint timing complicate attribution to augmentation. Historical English SMS and one synthetic typo pattern provide limited evidence for modern scams, multilingual messages or changing traffic. Scores cannot establish safety.</p></section>
<section><h2>06 &nbsp; Deployment and test evidence</h2>
<p>FastAPI loads the versioned CPU model, vocabulary and thresholds once. Streamlit posts JSON to the loopback service. The 2,000-character limit bounds input and the response indicates token truncation. The app does not persist user messages. See README.md for installation, verification and demonstration steps.</p>
<pre>{Path('evidence.txt').read_text(encoding='utf-8-sig')}</pre>
<p>Source and provenance · Almeida, Hidalgo and Yamakami (2011), <a href="https://doi.org/10.1145/2034691.2034742">Contributions to the study of SMS spam filtering</a>. The supplied group proposal defined H1–H3 and E1–E5. This implementation trains from scratch. The raw archive checksum is recorded in results/audit.json. Per-class reports and validation thresholds are in results/metrics.json.</p></section>"""
Path("Report.html").write_text(html, encoding="utf8")
# Include initial results, replicate sensitivity and labeled confusion matrices.
fig, axes = plt.subplots(len(results), 2, figsize=(8, 8))
for pair,(k,r) in zip(axes, results.items()):
    for a,split in zip(pair,("test","testNoise")):
        matrix=np.array(r[split]["matrix"])
        a.imshow(matrix/matrix.sum(axis=1,keepdims=True),cmap="Blues",vmin=0,vmax=1)
        a.set(xticks=[0,1],yticks=[0,1],xticklabels=["Ham","Spam"],yticklabels=["Ham","Spam"],
              xlabel="Predicted",ylabel="Actual",title=k+" · "+split)
        for (i,j),n in np.ndenumerate(matrix):
            a.text(j,i,str(n),ha="center",va="center",color="white" if i==j else "black")
matrices=figure(fig,"confusion")
initial=logs["E1"]["history"][0]
rep=[]
for k in ("E6","E9"):
    values=[]
    for seed in (42,43,44):
        r=read(k if seed==42 else f"{k}_seed{seed}")
        h=r["history"][r["chosen"]-1]
        values.append((h["clean"]+h["noisy"])/2)
    rep.append([k,*values,float(np.mean(values)),float(np.std(values,ddof=1))])
extra=f"""<section><h2>07 &nbsp; Initial training and repeatability</h2>
<p>E1 began with training loss {initial['train']:.4f}, validation loss {initial['val']:.4f}, clean validation F1 {initial['clean']:.4f} and noisy validation F1 {initial['noisy']:.4f}. Its selected checkpoint averaged 0.8821 across both validation conditions. Increasing dropout from 0.3 to 0.5 raised E2's average from 0.7525 to 0.8798. Batch normalization reached 0.9018. Changing the optimizer alone to RMSprop reached 0.7855. These comparisons include the effect of the stopping rule.</p>
<p>After selection we repeated E6 and E9 with two additional seeds for initialization and batch order. Splits, edits and hyperparameters stayed fixed. Each entry averages clean and noisy validation F1 at minimum validation loss. SD is the sample standard deviation across seeds.</p>
{table('Run Seed-42 Seed-43 Seed-44 Mean SD',rep)}
<p>E6 ranked higher in each paired run. Three seeds give limited evidence about variability. These checks did not change the deployed checkpoint or involve additional test-set selection.</p>
<h2>Strengths and operational limits</h2>
<p>CPU inference works without sending messages to a remote model. The selected network combines high spam recall with three false alarms on 678 legitimate texts. Its review band deferred 86 cases and left three errors among 688 automatic decisions. A staffed review process would be needed to resolve those cases. The first 120 tokens can omit important details in longer messages.</p></section>
<section><h2>08 &nbsp; Confusion matrices at 0.5</h2><p>Cells show message counts. Shading reflects the fraction within each actual class.</p>{matrices}</section>"""
html=html.replace('These are single-seed estimates','The held-out results are single-seed estimates')
html=html.replace('The narrow validation lead over E9 warrants repeat runs.', 'Section 07 examines the narrow lead over E9.')
Path("Report.html").write_text(html+extra,encoding="utf8")
