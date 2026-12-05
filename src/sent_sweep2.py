"""Sentiment model selection: sparse lexical features, 5-fold CV, OOF saved for blending.

Vectorisers are fitted once per feature space and reused across classifier
hyper-parameters so the sweep stays cheap on a CPU-only box.
"""
import os, re, json, time, itertools
import numpy as np, pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.environ.get("MDS_CACHE", r"E:\workbuddystorage\MDS5020-Group Project\output")
os.makedirs(CACHE, exist_ok=True)


def clean(s):
    s = str(s).lower()
    s = s.replace("\u2019", "'").replace("\u2018", "'")
    s = re.sub(r"[\u3000\xa0]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


d = pd.read_excel(os.path.join(ROOT, "Subtask1-sentiment_analysis", "training_news-sentiment.xlsx"))
txt = [clean(x) for x in d["news_title"]]
y = np.asarray([0 if v == -1 else 1 for v in d["sentiment"]], dtype=int)

FEATS = {
    "char35_md2": lambda: TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2),
    "char25_md1": lambda: TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=1),
    "word12": lambda: TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, strip_accents="unicode", token_pattern=r"(?u)\b\w+\b"),
    "char35+word12": lambda: None,   # handled specially
}

skf = list(StratifiedKFold(5, shuffle=True, random_state=42).split(txt, y))


def nb_ratio(X, y):
    """NB log-count ratio used by NB-SVM (Wang & Manning)."""
    p = np.asarray(X[y == 1].sum(0)).ravel() + 1.0
    q = np.asarray(X[y == 0].sum(0)).ravel() + 1.0
    return np.log((p / p.sum()) / (q / q.sum()))


def run_feature(name, make_vec, clf_name, C):
    sc, oof = [], np.zeros(len(y))
    t0 = time.time()
    for tr, te in skf:
        Xtr_t = [txt[i] for i in tr]
        Xte_t = [txt[i] for i in te]
        v = make_vec()
        A = v.fit_transform(Xtr_t); B = v.transform(Xte_t)
        if clf_name.startswith("nb"):
            w = nb_ratio(A, y[tr])
            A = A.multiply(w).tocsr(); B = B.multiply(w).tocsr()
        if clf_name in ("lr", "lr_nb"):
            m = LogisticRegression(C=C, max_iter=3000, class_weight="balanced")
        elif clf_name == "svc":
            m = LinearSVC(C=C, class_weight="balanced")
        elif clf_name == "sgd":
            m = SGDClassifier(loss="modified_huber", alpha=C, max_iter=2000, class_weight="balanced",
                              random_state=0)
        elif clf_name == "mnb":
            m = MultinomialNB(alpha=C)
        m.fit(A, y[tr])
        if hasattr(m, "predict_proba"):
            p = m.predict_proba(B)
        else:
            s = m.decision_function(B)
            p = np.vstack([1 / (1 + np.exp(-s)), 1 / (1 + np.exp(s))]).T
        oof[te] = p[:, 1]
        sc.append(f1_score(y[te], p.argmax(1), average="weighted"))
    key = f"{name}|{clf_name}|C={C}"
    print(f"{key:34s} wF1={np.mean(sc):.4f} +/- {np.std(sc):.4f}  ({time.time()-t0:.0f}s)", flush=True)
    return key, float(np.mean(sc)), float(np.std(sc)), oof


results, oofs = {}, {}
plan = [
    ("char35_md2", "lr", 4.0), ("char35_md2", "lr", 8.0), ("char35_md2", "lr", 16.0),
    ("char25_md1", "lr", 4.0), ("char25_md1", "lr", 8.0),
    ("word12", "lr", 4.0), ("word12", "lr", 8.0),
    ("char35_md2", "lr_nb", 4.0),
    ("char35_md2", "svc", 0.5), ("char35_md2", "svc", 1.0),
    ("char35_md2", "sgd", 1e-5),
    ("char35_md2", "mnb", 0.3),
]
for name, cname, C in plan:
    if name == "char35+word12":
        continue
    key, m, s, oof = run_feature(name, FEATS[name], cname, C)
    results[key] = {"mean": m, "std": s, "feat": name, "clf": cname, "C": C}
    oofs[key] = oof

# ---- blends of OOF probability vectors ----
def best_blend():
    keys = list(oofs)
    cands = []
    for k1, k2 in itertools.combinations(keys, 2):
        for w in (0.3, 0.5, 0.7):
            p = w * oofs[k1] + (1 - w) * oofs[k2]
            cands.append((f1_score(y, (p > 0.5).astype(int), average="weighted"), k1, k2, w))
    cands.sort(reverse=True)
    return cands[:6]

b = best_blend()
for f1, k1, k2, w in b:
    print(f"blend wF1={f1:.4f}  {w:.1f}*{k1} + {1-w:.1f}*{k2}")
results["_blends"] = [{"wF1": float(f), "a": k1, "b": k2, "w": w} for f, k1, k2, w in b]
json.dump(results, open(os.path.join(CACHE, "sentiment_sweep2.json"), "w"), indent=2)
np.savez(os.path.join(CACHE, "sentiment_oof2.npz"), y=y, **oofs)
print("saved")
