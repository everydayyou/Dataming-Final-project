"""Local sanity test: endpoints, response schema and per-request latency.

Run from the project root:
  MODEL_DIR=.../models python deploy/test_api.py
"""
import os, sys, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi.testclient import TestClient
import serve

client = TestClient(serve.app)

CASES = [
    ("sentiment", "/predict_sentiment", [
        {"news_text": "METALS-Zinc surges 12 pct after Glencore cuts output, fuelling metals rally"},
        {"news_text": "Demand has fluctuated significantly and the situation is expected to remain unstable."},
    ]),
    ("topic", "/predict_topic", [
        {"news_text": "奇德新材:独立董事候选人声明-谢泓"},
        {"news_text": "太极实业:2022年度独立董事述职报告"},
    ]),
]

for name, url, cases in CASES:
    ts = []
    for body in cases:
        t0 = time.perf_counter()
        r = client.post(url, json=body)
        ts.append((time.perf_counter() - t0) * 1000)
        assert r.status_code == 200, r.text
        print(url, json.dumps(r.json(), ensure_ascii=False))
    print(f"[{name}] request ms: {[round(t, 2) for t in ts]}")

# rough single-thread throughput estimate over the provided training texts
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for model, path, col, n in [
    (serve.SENT, "Subtask1-sentiment_analysis/training_news-sentiment.xlsx", "news_title", 300),
    (serve.TOPIC, "Subtask2-topic_classification/training_news-topic.xlsx", "news_title", 300),
]:
    texts = pd.read_excel(os.path.join(ROOT, path), usecols=[col])[col].tolist()[:n]
    t0 = time.perf_counter()
    model.predict_many(texts)
    print(f"{path.split('/')[0]}: {n} texts in {time.perf_counter()-t0:.3f}s "
          f"({(time.perf_counter()-t0)/n*1000:.2f} ms/text)")
