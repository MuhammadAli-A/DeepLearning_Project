from fastapi import FastAPI
from pydantic import BaseModel, Field, ConfigDict
from model import load

app = FastAPI(title="SpamShield", version="1.0")
predict = load()


class SMS(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    text: str = Field(min_length=1, max_length=2000)


@app.get("/health")
def health():
    return {"ready": True}


@app.post("/predict")
def classify(sms: SMS):
    return predict(sms.text)
