import json
from datetime import datetime, timezone
from pathlib import Path

import requests
import torch
from model import decide, load

url = "http://127.0.0.1:8123"
direct = load()
print(datetime.now(timezone.utc).isoformat())
assert requests.get(url+"/health", timeout=5).json()["ready"]
print("PASS API ready")
for text in ["Meet you outside at six", "Free prize! Call now to claim your cash reward!", "hello "*121]:
    r = requests.post(url+"/predict", json={"text":text}, timeout=5)
    result = r.json()
    assert r.status_code == 200 and result == direct(text)
    assert result["decision"] in ("spam","review","ham") and 0 <= result["score"] <= 1
    assert result["truncated"] == (len(text.split()) > 120)
    print("PASS HTTP 200 and direct match", json.dumps(result))
for body in [{}, {"text": ""}, {"text":"  "}, {"text":"a"*2001}, {"text":123}]:
    assert requests.post(url+"/predict", json=body, timeout=5).status_code == 422
    print("PASS HTTP 422", len(str(body)), "payload characters")
lo, hi = torch.load("spamshield-v1.pt", weights_only=True)["limits"]
assert [decide(x, lo, hi) for x in (0, lo, hi-1e-6, hi, 1)] == ["ham","review","review","spam","spam"]
print("PASS decision boundaries", lo, hi)
try:
    load(Path("absent-model.pt"))
except RuntimeError as e:
    assert "Missing checkpoint" in str(e)
    print("PASS missing artifact")
else:
    raise AssertionError("Expected missing checkpoint failure")
assert requests.get("http://127.0.0.1:8511/_stcore/health", timeout=5).status_code == 200
from streamlit.testing.v1 import AppTest
page = AppTest.from_file("ui.py").run(timeout=20)
page.text_area[0].set_value("Meet you outside at six")
page.button[0].click().run(timeout=20)
assert not page.exception and page.metric[0].value.lower() == direct("Meet you outside at six")["decision"]
print("PASS Streamlit health and form submission through live API")

import shutil
import subprocess
import sys
import tempfile

with tempfile.TemporaryDirectory() as folder:
    for source in ("model.py","api.py"):
        shutil.copy(source, folder)
    proc = subprocess.run([sys.executable, "-c", "import api"], cwd=folder,
                          capture_output=True, text=True, timeout=45)
    assert proc.returncode and "Missing checkpoint" in proc.stderr
    print("PASS isolated API startup rejects absent checkpoint")
