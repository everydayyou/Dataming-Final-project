"""Encoder embeddings + linear head (linear probing) for the sentiment task.

CPU-only friendly: one forward pass over the training set, then 5-fold CV of a
logistic-regression head on the frozen embeddings.

  python src/probe_sentiment.py --model ProsusAI/finbert
"""
import os, re, json, time, argparse
import numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score
from transformers import AutoTokenizer, AutoModel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.environ.get("MDS_CACHE", r"E:\workbuddystorage\MDS5020-Group Project\output")
os.makedirs(CACHE, exist_ok=True)


def load():
    d = pd.read_excel(os.path.join(ROOT, "Subtask1-sentiment_analysis", "training_news-sentiment.xlsx"))
    txt = [re.sub(r"\s+", " ", str(x)).strip() for x in d["news_title"]]
    y = np.asarray([0 if v == -1 else 1 for v in d["sentiment"]], dtype=int)
    return txt, y


@torch.no_grad()
def embed(model_name, texts, max_len=96, bs=64, pooling="cls"):
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).eval()
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "8")))
    out = []
    t0 = time.time()
    for i in range(0, len(texts), bs):
        chunk = texts[i:i + bs]
        e = tok(chunk, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        h = model(**e).last_hidden_state
        if pooling == "cls":
            v = h[:, 0]
        else:
            mask = e["attention_mask"].unsqueeze(-1).float()
            v = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
        out.append(v.numpy().astype(np.float32))
        if (i // bs) % 20 == 0:
            print(f"  {i}/{len(texts)} ({time.time()-t0:.0f}s)", flush=True)
    return np.vstack(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ProsusAI/finbert")
    ap.add_argument("--pooling", default="cls")
    ap.add_argument("--max-len", type=int, default=96)
    args = ap.parse_args()

    tag = args.model.split("/")[-1] + f"_{args.pooling}"
    cache_f = os.path.join(CACHE, f"emb_sent_{tag}.npz")
    texts, y = load()
    if os.path.exists(cache_f):
        z = np.load(cache_f)
        X, y = z["X"], z["y"]
        print("loaded cache", X.shape)
    else:
        t0 = time.time()
        X = embed(args.model, texts, args.max_len, pooling=args.pooling)
        print(f"embedded {X.shape} in {time.time()-t0:.0f}s")
        np.savez_compressed(cache_f, X=X, y=y)

    for C in [0.1, 0.3, 1.0, 3.0, 10.0]:
        skf = StratifiedKFold(5, shuffle=True, random_state=42)
        sc = []
        for tr, te in skf.split(X, y):
            p = Pipeline([("s", StandardScaler()),
                          ("c", LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))])
            p.fit(X[tr], y[tr])
            sc.append(f1_score(y[te], p.predict(X[te]), average="weighted"))
        print(f"C={C:<5} 5fold wF1={np.mean(sc):.4f} +/- {np.std(sc):.4f}", flush=True)
        json.dump({"model": args.model, "C": C, "mean": float(np.mean(sc)), "std": float(np.std(sc))},
                  open(os.path.join(CACHE, f"probe_{tag}_C{C}.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
