"""Fit the selected sentiment pipeline on all training rows, export and verify.

Selected by 5-fold CV (see src/sent_sweep2.py):
  char_wb 2-5, sublinear_tf, min_df=1 + LogisticRegression(C=8, balanced)
  CV weighted-F1 = 0.8330 +/- 0.0087
"""
import argparse, os, re, json, pickle
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score

from bundle_export import export_bundle, check_equivalence

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def clean(s):
    s = str(s).lower().replace("\u2019", "'").replace("\u2018", "'")
    s = re.sub(r"[\u3000\xa0]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def make_pipeline():
    return Pipeline([
        ("v", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True,
                              min_df=1, lowercase=False)),
        ("c", LogisticRegression(C=8.0, max_iter=3000, class_weight="balanced")),
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "models", "sentiment"))
    args = ap.parse_args()

    d = pd.read_excel(os.path.join(ROOT, "Subtask1-sentiment_analysis", "training_news-sentiment.xlsx"))
    txt = [clean(x) for x in d["news_title"]]
    y = np.asarray([0 if v == -1 else 1 for v in d["sentiment"]], dtype=int)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = []
    for k, (tr, te) in enumerate(skf.split(txt, y), 1):
        p = make_pipeline().fit([txt[i] for i in tr], y[tr])
        pr = p.predict([txt[i] for i in te])
        score = float(f1_score(y[te], pr, average="weighted"))
        folds.append(score)
        print(f"FOLD {k} wF1={score:.6f}", flush=True)

    chosen = {
        "folds": folds,
        "mean": float(np.mean(folds)),
        "std": float(np.std(folds)),
        "feat": "char25_md1",
        "clf": "lr",
        "C": 8.0,
    }
    print(f"CV wF1 {chosen['mean']:.6f} +/- {chosen['std']:.6f}", flush=True)

    pipe = make_pipeline()
    pipe.fit(txt, y)

    out = args.out_dir
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "pipeline.joblib"), "wb") as f:
        pickle.dump(pipe, f)

    with open(os.path.join(out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({
            "task": "sentiment",
            "labels": [-1, 1],
            "base": "tfidf_char_wb_2_5_min_df1_sublinear + LogisticRegression(C=8, balanced)",
            "cv5_weighted_f1": {"mean": chosen["mean"], "std": chosen["std"]},
            "n_train": int(len(txt)),
            "positive_ratio": float(y.mean()),
        }, f, indent=2, ensure_ascii=False)

    export_bundle([(pipe, 1.0)], out, clean="en", classes=[-1, 1],
                  extra_meta={"cv5_weighted_f1": chosen})
    idx = np.random.RandomState(0).choice(len(txt), 200, replace=False)
    bad, mx = check_equivalence([(pipe, 1.0)], out, [txt[i] for i in idx])
    if bad or mx > 1e-5:
        raise SystemExit(f"bundle mismatch: mism={bad} maxdp={mx}")
    print(f"[done] sentiment model -> {out}")


if __name__ == "__main__":
    main()
