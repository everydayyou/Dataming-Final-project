"""Final topic pipeline: 5-fold CV, full-data fit, dependency-free export, equivalence check."""
import os, re, json, time, argparse
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, classification_report

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.environ.get("MDS_CACHE", r"E:\workbuddystorage\MDS5020-Group Project\output")
TOPIC_LABELS = ["上市保荐书", "保荐/核查意见", "公司章程", "公司章程修订", "关联交易", "分配方案决议公告",
                "分配方案实施", "分配预案", "半年度报告全文", "发行保荐书", "年度报告全文", "年度报告摘要",
                "独立董事候选人声明", "独立董事提名人声明", "独立董事述职报告", "股东大会决议公告",
                "诉讼仲裁", "高管人员任职变动"]
TOPIC_IDS = [str(i + 1) for i in range(len(TOPIC_LABELS))]


def clean(s):
    s = str(s).replace("：", ":").replace("（", "(").replace("）", ")").replace("，", ",")
    s = re.sub(r"[\u3000\xa0]", " ", s)
    return re.sub(r"\s+", "", s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--C", type=float, default=10.0)
    ap.add_argument("--nmin", type=int, default=1)
    ap.add_argument("--nmax", type=int, default=4)
    ap.add_argument("--min-df", type=int, default=2)
    args = ap.parse_args()

    d = pd.read_excel(os.path.join(ROOT, "Subtask2-topic_classification", "training_news-topic.xlsx"))
    txt = [clean(x) for x in d["news_title"]]
    raw = [str(t) for t in d["topic"]]
    y = np.asarray([TOPIC_LABELS.index(t) for t in raw], dtype=int)

    def mk():
        return Pipeline([
            ("v", TfidfVectorizer(analyzer="char_wb", ngram_range=(args.nmin, args.nmax),
                                  sublinear_tf=True, min_df=args.min_df, lowercase=False)),
            ("c", LogisticRegression(C=args.C, max_iter=3000, class_weight="balanced")),
        ])

    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    scores, reports = [], []
    t0 = time.time()
    for k, (tr, te) in enumerate(skf.split(txt, y), 1):
        p = mk().fit([txt[i] for i in tr], y[tr])
        pr = p.predict([txt[i] for i in te])
        f1 = f1_score(y[te], pr, average="weighted")
        scores.append(f1)
        print(f"FOLD {k} wF1={f1:.4f}", flush=True)
        if k == 1:
            reports.append(classification_report(y[te], pr, target_names=TOPIC_LABELS,
                                                 output_dict=True, zero_division=0))
    cv = {"folds": scores, "mean": float(np.mean(scores)), "std": float(np.std(scores)),
          "params": vars(args), "n_train": int(len(txt)), "n_classes": len(TOPIC_LABELS)}
    print(f"CV wF1 {cv['mean']:.4f} +/- {cv['std']:.4f}  ({time.time()-t0:.0f}s)")
    os.makedirs(CACHE, exist_ok=True)
    json.dump(cv, open(os.path.join(CACHE, "topic_cv.json"), "w"), indent=2, ensure_ascii=False)
    json.dump(reports, open(os.path.join(CACHE, "topic_fold1_report.json"), "w"),
              indent=2, ensure_ascii=False)

    out = os.path.join(ROOT, "models", "topic")
    os.makedirs(out, exist_ok=True)
    pipe = mk().fit(txt, y)
    import joblib
    joblib.dump(pipe, os.path.join(out, "pipeline.joblib"))
    json.dump({"labels": TOPIC_LABELS, "topic_ids": TOPIC_IDS, "cv": cv,
               "base": "tfidf_charwb_1_4_min_df2 + LogisticRegression(C=10, balanced)"},
              open(os.path.join(out, "meta.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    from bundle_export import export_bundle, check_equivalence
    export_bundle([(pipe, 1.0)], out, clean="zh", classes=TOPIC_IDS,
                  extra_meta={"cv5": cv, "labels_zh": TOPIC_LABELS})
    idx = np.random.RandomState(0).choice(len(txt), 200, replace=False)
    bad, mx = check_equivalence([(pipe, 1.0)], out, [txt[i] for i in idx])
    if bad or mx > 1e-5:
        raise SystemExit(f"bundle mismatch: mism={bad} maxdp={mx}")
    print("saved", out)


if __name__ == "__main__":
    main()
