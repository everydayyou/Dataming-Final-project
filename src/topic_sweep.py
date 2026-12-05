"""Focused 5-fold sweep for the Chinese topic task."""
import re, json, time, os
import numpy as np, pandas as pd
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB
from sklearn.ensemble import VotingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.environ.get("MDS_CACHE", r"E:\workbuddystorage\MDS5020-Group Project\output")
d = pd.read_excel(os.path.join(ROOT, "Subtask2-topic_classification", "training_news-topic.xlsx"))
txt = [re.sub(r"\s+", "", str(x).replace("：", ":").replace("（", "(").replace("）", ")")) for x in d["news_title"]]
lab = sorted(d["topic"].unique())
y = np.asarray([lab.index(t) for t in d["topic"]], dtype=int)

V = lambda a, b, md=2: TfidfVectorizer(analyzer="char_wb", ngram_range=(a, b), sublinear_tf=True, min_df=md)


def pipe_lr(a=1, b=4, md=2, C=10.0):
    return Pipeline([("v", V(a, b, md)), ("c", LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))])


def pipe_svc(a=1, b=4, md=2, C=1.0):
    return Pipeline([("v", V(a, b, md)), ("c", LinearSVC(C=C, class_weight="balanced"))])


def pipe_union_lr():
    return Pipeline([("f", FeatureUnion([("c14", V(1, 4)), ("c23", V(2, 3, 1)), ("c5", V(4, 5, 1))])),
                     ("c", LogisticRegression(C=10, max_iter=3000, class_weight="balanced"))])


def pipe_vote():
    return Pipeline([("v", V(1, 4)), ("c", VotingClassifier(
        [("lr", LogisticRegression(C=10, max_iter=3000, class_weight="balanced")),
         ("svc", LinearSVC(C=1.0, class_weight="balanced")),
         ("nb", ComplementNB(alpha=0.3))], voting="soft", weights=[2, 2, 1]))])


CAND = {
    "A_lr_c14_md2": lambda: pipe_lr(1, 4, 2, 10),
    "B_lr_c14_md1": lambda: pipe_lr(1, 4, 1, 10),
    "C_lr_c15_md2": lambda: pipe_lr(1, 5, 2, 10),
    "D_lr_union": pipe_union_lr,
    "E_svc_c14": lambda: pipe_svc(1, 4, 2, 1.0),
    "F_svc_c12": lambda: pipe_svc(1, 2, 1, 1.0),
    "G_vote": pipe_vote,
}

res = {}
for name, mk in CAND.items():
    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    sc, t0 = [], time.time()
    for tr, te in skf.split(txt, y):
        m = mk().fit([txt[i] for i in tr], y[tr])
        sc.append(f1_score(y[te], m.predict([txt[i] for i in te]), average="weighted"))
    res[name] = {"mean": float(np.mean(sc)), "std": float(np.std(sc)), "sec": time.time() - t0}
    print(f"{name:14s} wF1={np.mean(sc):.4f} +/- {np.std(sc):.4f}  ({time.time()-t0:.0f}s)", flush=True)

os.makedirs(OUT, exist_ok=True)
json.dump(res, open(os.path.join(OUT, "topic_sweep.json"), "w"), indent=2)
print("saved")
