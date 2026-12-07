"""HTTP inference service for the MDS5020 group project.

Both pipelines are TF-IDF + linear models exported to numpy bundles, so the
container needs no torch / sklearn / GPU and stays far below the RAM cap.

Endpoints (port 5020, JSON UTF-8):
  POST /predict_sentiment  {"news_text": "..."} -> {"sentiment": -1|1, "probability": p}
  POST /predict_topic      {"news_text": "..."} -> {"topic": "1".."18", "probability": p}
"""
import os
import sys
import time
from typing import Optional

from fastapi import FastAPI
from pydantic import BaseModel

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
MODELS = os.environ.get("MODEL_DIR", os.path.join(HERE, "models"))

from linear_np import LinearBundle  # noqa: E402

SENT = None
TOPIC = None


class NewsIn(BaseModel):
    news_text: Optional[str] = ""


def _clip_prob(prob: float) -> float:
    return round(min(1.0, max(0.0, float(prob))), 6)


def load_models():
    """Called once at import/start-up: everything is in memory before request 1."""
    global SENT, TOPIC
    t0 = time.time()
    SENT = LinearBundle(os.path.join(MODELS, "sentiment"))
    TOPIC = LinearBundle(os.path.join(MODELS, "topic"))
    SENT.predict_one("warm up .")
    TOPIC.predict_one("预热")
    print(f"[startup] models loaded in {time.time() - t0:.2f}s", flush=True)


app = FastAPI(title="MDS5020 API", docs_url=None, redoc_url=None)
load_models()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict_sentiment")
def predict_sentiment(body: NewsIn):
    lab, prob = SENT.predict_one(body.news_text or "")
    return {"sentiment": int(lab), "probability": _clip_prob(prob)}


@app.post("/predict_topic")
def predict_topic(body: NewsIn):
    lab, prob = TOPIC.predict_one(body.news_text or "")
    return {"topic": str(lab), "probability": _clip_prob(prob)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "5020")), log_level="warning")
