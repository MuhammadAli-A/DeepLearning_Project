import re
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
torch.set_num_threads(1)


def normalize(text):
    return " ".join(text.casefold().split())


def tokens(text):
    return re.findall(r"https?://|www\.|\w+|[^\w\s]", normalize(text))


def encode(text, vocab):
    return torch.tensor([vocab.get(t, 1) for t in tokens(text)[:120]] or [1])


class Detector(nn.Module):
    def __init__(self, bi=True, dropout=.3, bn=False, **kwargs):
        super().__init__()
        width = 128 if bi else 64
        self.embedding = nn.Embedding(8000, 64, padding_idx=0)
        self.lstm = nn.LSTM(64, 64, batch_first=True, bidirectional=bi)
        self.head = nn.Sequential(nn.BatchNorm1d(width) if bn else nn.Identity(),
                                  nn.Dropout(dropout), nn.Linear(width, 1))

    def forward(self, x):
        packed = nn.utils.rnn.pack_padded_sequence(
            self.embedding(x), x.ne(0).sum(1), batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(packed)
        return self.head(h.transpose(0, 1).flatten(1)).flatten()


def decide(score, low, high):
    return "ham" if score < low else "review" if score < high else "spam"


def load(path=ROOT / "spamshield-v1.pt"):
    if not path.is_file():
        raise RuntimeError(f"Missing checkpoint {path}. Run train.py first.")
    data = torch.load(path, map_location="cpu", weights_only=True)
    model = Detector(**data["config"])
    model.load_state_dict(data["weights"])
    model.eval()

    @torch.inference_mode()
    def predict(text):
        score = model(encode(text, data["vocab"])[None]).sigmoid().item()
        return dict(score=score, decision=decide(score, *data["limits"]),
                    truncated=len(tokens(text)) > 120, model=data["run"])
    return predict
