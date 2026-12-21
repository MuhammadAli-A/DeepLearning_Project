# SpamShield

**SMS spam detection with a bidirectional LSTM and an option for human review.**

SpamShield classifies English text messages locally. A PyTorch model scores each message, FastAPI exposes the prediction endpoint, and Streamlit displays the result. The trained model is included, so you can try the application without downloading the dataset or training a network.

[Quick start](#quick-start) · [REST API](#rest-api) · [Results](#results) · [Reproduce the experiments](#reproduce-the-experiments)

| Legitimate message | Spam message |
|:---:|:---:|
| ![Meeting reminder classified as ham](docs/ham.png) | ![Prize offer classified as spam](docs/spam.png) |

## Quick start

Tested on Windows with Python 3.15.2 (64-bit) and CPU inference. Run these commands in PowerShell.

```powershell
git clone https://github.com/MuhammadAli-A/DeepLearning_Project.git
cd DeepLearning_Project
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
./start.ps1
```

Open the [Streamlit app](http://127.0.0.1:8511) or [interactive API documentation](http://127.0.0.1:8123/docs). Try `Meet you outside at six` and `Free prize! Call now to claim your cash reward!`.

The launcher prints both process IDs. To stop the background services, end those process trees in Task Manager. If PowerShell scripts are disabled, run these commands in separate terminals and use Ctrl+C to stop each one.

```powershell
.venv/Scripts/python -m uvicorn api:app --host 127.0.0.1 --port 8123 --no-access-log
.venv/Scripts/python -m streamlit run ui.py --server.address 127.0.0.1 --server.port 8511 --browser.gatherUsageStats false
```

## REST API

Check readiness with `GET /health`. Send a message to `POST /predict`.

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8123/predict -Method Post -ContentType application/json -Body '{"text":"Meet you outside at six"}'
```

```json
{
  "score": 0.06923694163560867,
  "decision": "ham",
  "truncated": false,
  "model": "E6"
}
```

The API accepts one nonblank string of up to 2,000 characters after trimming. Invalid input returns HTTP 422. The model reads the first 120 tokens and sets `truncated` when it omits tokens.

| Spam score | Decision | Meaning |
|---|---|---|
| Below 0.10 | `ham` | Likely legitimate |
| 0.10 to below 0.95 | `review` | Leave the decision to a person |
| 0.95 or higher | `spam` | Likely spam |

The network learns two classes. A separate rule applies the review thresholds selected on validation data. Scores are uncalibrated. A low score cannot establish whether a link or sender is safe.

## Results

The selected model caught **90 of 96 spam messages** and incorrectly flagged **3 of 678 legitimate messages** on the clean test set at a fixed threshold of 0.5.

| Test condition | Accuracy | Spam precision | Spam recall | Spam F1 |
|---|---:|---:|---:|---:|
| Original messages | 98.84% | 96.77% | 93.75% | 95.24% |
| Paired spelling edits | 98.71% | 97.78% | 91.67% | 94.62% |

With review enabled, the model decided **688 of 774 messages** automatically and deferred 86. The error rate fell from 9/774 (1.16%) across forced decisions to 3/688 (0.44%) among automatic decisions. We did not measure the accuracy of human reviewers.

### What changed across experiments?

We compared 11 configurations and ran four additional trials using different seeds. Each run saved the checkpoint with the lowest clean validation loss. We ranked checkpoints by average clean and noisy validation spam F1.

| Configuration | Clean test F1 | Noisy test F1 |
|---|---:|---:|
| E1 · Original BiLSTM | 95.24% | 95.08% |
| E2 · BiLSTM with spelling edits | 74.53% | 82.35% |
| E6 · E2 with batch normalization | 95.24% | 94.62% |

Spelling edits alone failed to improve robustness. E1 slightly outperformed E6 on noisy test messages. We kept E6 because it led on validation data. Its validation loss reached a minimum at epoch 2 and then rose as training loss continued to fall.

[Classification reports](results/metrics.json) · [Confusion matrices](results/confusion.png) · [Learning curves](results/loss.png) · [Class and length distributions](results/distribution.png)

## Model design

The tokenizer preserves digits, punctuation and URL markers. A learned embedding maps each token to 64 features. A forward and a backward LSTM each produce 64 features. The network concatenates these states, applies batch normalization and 30% dropout during training, then produces one logit. A sigmoid converts the logit into the score used by the API.

E6 used Adam at a learning rate of 0.001, batches of 32 and weighted binary cross-entropy. The positive weight of 7.04 reflects the training class ratio. The [inference bundle](spamshield-v1.pt) contains the weights, training vocabulary, model configuration and review thresholds.

## Reproduce the experiments

Use a separate clone for training. The commands replace the saved results and model bundle. The downloader verifies the original archive against a pinned SHA-256 checksum.

```powershell
.venv/Scripts/python download_data.py
.venv/Scripts/python train.py
.venv/Scripts/python evaluate.py
.venv/Scripts/python repeat.py
.venv/Scripts/python audit.py
```

The [notebook](SpamShield.ipynb) runs the same scripts with a Jupyter-compatible Python kernel. Training creates local split manifests and per-run checkpoints. These files and the raw archive are excluded from version control.

### Verify the deployment

Start or restart both services from the same clone after changing the model. Run the checks in another terminal.

```powershell
.venv/Scripts/python verify.py
```

The checks cover health, valid and invalid inputs, truncation, threshold boundaries, missing artifacts, agreement with direct inference and a Streamlit submission. After reproducing all experiments, use `report.py` to generate the HTML report. Its written analysis describes the original runs.

[Application checks](evidence.txt) · [Checkpoint audit](audit.txt) · [Notebook parity](parity.txt)

## Data and limitations

We used the [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) by Tiago Almeida and José María Gómez Hidalgo, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Case and whitespace normalization removed 415 repeats from 5,574 messages. A stratified split with seed 42 assigned 3,611 messages to training, 774 to validation and 774 to testing.

The historical English dataset contains similar message templates. One synthetic spelling edit cannot represent modern scams or multilingual traffic. The application has no authentication. Keep it on localhost and use synthetic messages for demonstrations.

## Project

CS455 Deep Learning · Air University Multan Campus · Fall 2026
Muhammad Ali and Muhammad Hassan
