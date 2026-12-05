"""Baseline sweep: classical TF-IDF + linear models, 5-fold CV weighted F1."""
import os, sys, json, time, re
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SENT = os.path.join(ROOT, "Subtask1-sentiment_analysis", "training_news-sentiment.xlsx")
TOPIC = os.path.join(ROOT, "Subtask2-topic_classification", "training_news-topic.xlsx")
OUT = os.environ.get("MDS_CACHE", r"E:\workbuddystorage\MDS5020-Group Project\output")

from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier, RidgeClassifier
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import FunctionTransformer


def norm_en(s):
    s = str(s).lower()
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def norm_zh(s):
    s = str(s)
    s = s.replace("：", ":").replace("（", "(").replace("）", ")")
    s = re.sub(r"\s+", "", s)
    return s


def cv_eval(make_pipe, texts, y, n_splits=5, tag=""):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    scores, t0 = [], time.time()
    for tr, te in skf.split(texts, y):
        pipe = make_pipe()
        pipe.fit([texts[i] for i in tr], y[tr])
        pred = pipe.predict([texts[i] for i in te])
        scores.append(f1_score(y[te], pred, average="weighted"))
    return float(np.mean(scores)), float(np.std(scores)), time.time() - t0


def main():
    res = {}

    # ---------- Subtask 1 ----------
    d1 = pd.read_excel(SENT)
    t1 = [norm_en(x) for x in d1["news_title"].tolist()]
    y1 = np.asarray(d1["sentiment"].astype(int).tolist(), dtype=int)
    print(f"[sentiment] n={len(t1)} pos={(y1==1).sum()} neg={(y1==-1).sum()}", flush=True)

    def p1_word(**kw):
        def f():
            return Pipeline([
                ("v", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1,
                                      strip_accents="unicode", lowercase=False, **kw)),
                ("c", LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced")),
            ])
        return f

    def p1_char(**kw):
        def f():
            return Pipeline([
                ("v", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True,
                                      min_df=2, lowercase=False, **kw)),
                ("c", LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced")),
            ])
        return f

    def p1_union():
        return Pipeline([
            ("f", FeatureUnion([
                ("w", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, strip_accents="unicode", lowercase=False)),
                ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2, lowercase=False)),
            ])),
            ("c", LogisticRegression(C=4.0, max_iter=3000, class_weight="balanced")),
        ])

    def p1_svc():
        return Pipeline([
            ("f", FeatureUnion([
                ("w", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, strip_accents="unicode", lowercase=False)),
                ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2, lowercase=False)),
            ])),
            ("c", CalibratedClassifierCV(LinearSVC(C=0.5, class_weight="balanced"), cv=3)),
        ])

    for name, mk in [("s1_logreg_word", p1_word()), ("s1_logreg_char", p1_char()),
                     ("s1_logreg_union", p1_union), ("s1_svc_union", p1_svc)]:
        m, s, dt = cv_eval(mk, t1, y1, tag=name)
        res[name] = {"mean": m, "std": s, "sec": dt}
        print(f"{name:18s} F1={m:.4f} +/- {s:.4f}  ({dt:.0f}s)", flush=True)

    # ---------- Subtask 2 ----------
    d2 = pd.read_excel(TOPIC)
    t2 = [norm_zh(x) for x in d2["news_title"].tolist()]
    lab = sorted(d2["topic"].unique())
    y2 = np.asarray(d2["topic"].astype(str).tolist(), dtype=object)
    print(f"[topic] n={len(t2)} classes={len(lab)}", flush=True)

    def p2_char(nmin=2, nmax=4):
        def f():
            return Pipeline([
                ("v", TfidfVectorizer(analyzer="char_wb", ngram_range=(nmin, nmax), sublinear_tf=True,
                                      min_df=2, lowercase=False)),
                ("c", LogisticRegression(C=10.0, max_iter=3000, class_weight="balanced")),
            ])
        return f

    def p2_char_svc(nmin=2, nmax=4):
        def f():
            return Pipeline([
                ("v", TfidfVectorizer(analyzer="char_wb", ngram_range=(nmin, nmax), sublinear_tf=True,
                                      min_df=2, lowercase=False)),
                ("c", CalibratedClassifierCV(LinearSVC(C=1.0, class_weight="balanced"), cv=3)),
            ])
        return f

    for name, mk in [("t2_logreg_c234", p2_char(2, 4)), ("t2_logreg_c1234", p2_char(1, 4)),
                     ("t2_svc_c234", p2_char_svc(2, 4))]:
        m, s, dt = cv_eval(mk, t2, y2, tag=name)
        res[name] = {"mean": m, "std": s, "sec": dt}
        print(f"{name:18s} F1={m:.4f} +/- {s:.4f}  ({dt:.0f}s)", flush=True)

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "baseline_sweep.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print("saved ->", os.path.join(OUT, "baseline_sweep.json"))


if __name__ == "__main__":
    main()
