"""Dependency-free inference for TF-IDF + linear classifiers (numpy only).

Supports the two analyzers used in this project (`char_wb` and plain word
n-grams) and an optional soft-voting blend of several models, reproducing
scikit-learn's `TfidfVectorizer.transform` / `predict_proba` numerics.
"""
import json
import os
import re

import numpy as np

_WORD_RE = re.compile(r"\b\w+\b", re.UNICODE)


class _Vec:
    def __init__(self, spec, idf):
        self.analyzer = spec["analyzer"]
        self.ngram_range = tuple(spec["ngram_range"])
        self.sublinear = spec.get("sublinear_tf", True)
        self.trim_empty = 0
        self.vocab = spec["vocab"]
        self.idf = idf

    def _grams(self, text):
        """Yield n-grams in the same order/counting scheme as scikit-learn."""
        mn, mx = self.ngram_range
        if self.analyzer == "char_wb":
            for word in text.split():
                w = " " + word + " "
                wl = len(w)
                for n in range(mn, mx + 1):
                    off = 0
                    yield w[off:off + n]
                    while off + n < wl:
                        off += 1
                        yield w[off:off + n]
                    if off == 0:
                        break
        else:  # word n-grams
            toks = _WORD_RE.findall(text)
            for n in range(mn, mx + 1):
                for i in range(len(toks) - n + 1):
                    yield " ".join(toks[i:i + n])

    def transform(self, text, n_features):
        x = np.zeros(n_features, dtype=np.float32)
        get = self.vocab.get
        for g in self._grams(text):
            j = get(g)
            if j is not None:
                x[j] += 1.0
        if self.sublinear:
            nz = x > 0
            x[nz] = 1.0 + np.log(x[nz])
        x *= self.idf
        nrm = float(np.sqrt((x * x).sum()))
        if nrm > 0:
            x /= nrm
        return x


class LinearBundle:
    """One or more TF-IDF+linear models blended by probability averaging."""

    def __init__(self, model_dir):
        self.meta = json.load(open(os.path.join(model_dir, "bundle.json"), encoding="utf-8"))
        z = np.load(os.path.join(model_dir, "weights.npz"))
        self.subs = []
        for i, m in enumerate(self.meta["models"]):
            vec = _Vec(m["vectorizer"], z[f"idf_{i}"])
            self.subs.append({
                "vec": vec,
                "coef": z[f"coef_{i}"],           # (n_classes, n_features)
                "intercept": z[f"intercept_{i}"],
                "weight": float(m.get("weight", 1.0)),
                "n_features": int(m["n_features"]),
            })
        self.classes = self.meta["classes"]        # e.g. [-1, 1] or topic ids
        self.clean = self.meta["clean"]            # "en" | "zh"
        self._re_ws = re.compile(r"\s+")

    def _prep(self, s):
        s = str(s)
        if self.clean == "en":
            s = s.lower().replace("\u2019", "'").replace("\u2018", "'")
            s = s.replace("\u3000", " ").replace("\xa0", " ")
            return self._re_ws.sub(" ", s).strip()
        s = s.replace("：", ":").replace("（", "(").replace("）", ")").replace("，", ",")
        s = s.replace("\u3000", " ").replace("\xa0", " ")
        return self._re_ws.sub("", s)

    def _proba_one(self, text):
        text = self._prep(text)
        acc, wsum = None, 0.0
        for s in self.subs:
            x = s["vec"].transform(text, s["n_features"])
            logit = s["coef"] @ x + s["intercept"]
            logit = logit - logit.max()
            p = np.exp(logit)
            p /= p.sum()
            acc = p * s["weight"] if acc is None else acc + p * s["weight"]
            wsum += s["weight"]
        return acc / wsum

    def predict_one(self, text):
        p = self._proba_one(text)
        k = int(p.argmax())
        return self.classes[k], float(p[k])

    def predict_many(self, texts):
        return [self.predict_one(t) for t in texts]
