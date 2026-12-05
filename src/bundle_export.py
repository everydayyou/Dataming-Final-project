"""Export scikit-learn TF-IDF + linear pipelines into the numpy bundle used by deploy/serve.py."""
import json
import os

import numpy as np


def export_bundle(models, out_dir, clean, classes, extra_meta=None):
    """models: list of (fitted sklearn Pipeline, weight).

    Pipeline must be {'v': TfidfVectorizer, 'c': linear classifier with coef_}.
    """
    os.makedirs(out_dir, exist_ok=True)
    arrays, metas = {}, []
    for i, (pipe, w) in enumerate(models):
        vec = pipe.named_steps["v"]
        clf = pipe.named_steps["c"]
        vocab = vec.vocabulary_
        n_features = len(vocab)
        idf = vec.idf_.astype(np.float32)
        coef = np.asarray(clf.coef_, dtype=np.float32)
        intercept = np.asarray(clf.intercept_, dtype=np.float32).ravel()
        if coef.shape[0] == 1:                      # binary LR: p(y=1)=sigmoid(z)
            # softmax([0, z]) == sigmoid(z), so keep the learned coefficients
            # on class 1 only; doubling z would over-confident the model.
            coef = np.vstack([np.zeros_like(coef), coef])
            intercept = np.array([0.0, intercept[0]], dtype=np.float32)
        arrays[f"idf_{i}"] = idf
        arrays[f"coef_{i}"] = coef
        arrays[f"intercept_{i}"] = intercept
        metas.append({
            "vectorizer": {
                "analyzer": vec.analyzer,
                "ngram_range": [int(x) for x in vec.ngram_range],
                "sublinear_tf": bool(vec.sublinear_tf),
                "lowercase": bool(vec.lowercase),
                "vocab": {g: int(j) for g, j in vocab.items()},
            },
            "n_features": int(n_features),
            "n_classes": int(coef.shape[0]),
            "weight": float(w),
        })
    np.savez_compressed(os.path.join(out_dir, "weights.npz"), **arrays)
    bundle = {"clean": clean, "classes": list(classes), "models": metas}
    if extra_meta:
        bundle.update(extra_meta)
    json.dump(bundle, open(os.path.join(out_dir, "bundle.json"), "w", encoding="utf-8"),
              ensure_ascii=False)
    sizes = [m["n_features"] for m in metas]
    print(f"[bundle] {out_dir}: {len(metas)} model(s), features={sizes}, "
          f"npz={os.path.getsize(os.path.join(out_dir, 'weights.npz'))/1e6:.1f} MB")


def check_equivalence(models, out_dir, texts, max_report=5):
    """Compare numpy bundle predictions against the sklearn pipelines."""
    import sys
    here = os.path.dirname(os.path.abspath(__file__))
    deploy = os.path.join(os.path.dirname(here), "deploy")
    sys.path.insert(0, deploy)
    from linear_np import LinearBundle

    b = LinearBundle(out_dir)
    wsum = sum(w for _, w in models)
    max_diff = 0.0
    mism = 0
    for t in texts:
        ref = None
        for pipe, w in models:
            p = pipe.predict_proba([t])[0] * w
            ref = p if ref is None else ref + p
        ref = ref / wsum
        got_label, got_p = b.predict_one(t)
        k = int(np.argmax(ref))
        max_diff = max(max_diff, abs(float(ref[k]) - got_p))
        if str(b.classes[k]) != str(got_label):
            mism += 1
    print(f"[check] n={len(texts)} label_mismatch={mism} max|dp|={max_diff:.2e}")
    return mism, max_diff
