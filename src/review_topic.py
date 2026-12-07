"""Reproduce and audit the existing topic model without exporting a new model."""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline


def read_mapping(repo, training_labels, training_ids, bundle, meta):
    page = PdfReader(repo / "Group Project Description-MDS5020.pdf").pages[0]
    pairs = re.findall(r"\b(\d{1,2})\s+'([^']+)'", page.extract_text())
    pairs.sort(key=lambda pair: int(pair[0]))
    ids, labels = map(list, zip(*pairs))
    if ids != [str(i) for i in range(1, 19)] or len(set(labels)) != 18:
        raise ValueError("The assignment must define 18 unique labels and IDs 1 through 18.")

    sources = {
        "training script": (training_ids, training_labels),
        "model metadata": (meta["topic_ids"], meta["labels"]),
        "inference bundle": (bundle.classes, bundle.meta["labels_zh"]),
    }
    for source, (source_ids, source_labels) in sources.items():
        if (source_ids, source_labels) != (ids, labels):
            raise ValueError(f"The topic mapping in the {source} differs from the assignment.")
    if any(model["coef"].shape[0] != 18 for model in bundle.subs):
        raise ValueError("The inference bundle must contain 18 classifier rows per model.")
    return ids, labels


def check_bundle(bundle, frame, ids, labels):
    examples = []
    for topic_id, label in zip(ids, labels):
        candidates = frame.loc[frame["topic"] == label, "news_title"].head(8)
        for title in candidates:
            predicted_id, probability = bundle.predict_one(title)
            if not isinstance(predicted_id, str) or predicted_id not in ids or not 0 <= probability <= 1:
                raise ValueError(f"Invalid output for {title!r}: {predicted_id!r}, {probability!r}")
            if predicted_id == topic_id:
                examples.append({"topic_id": topic_id, "label": label, "title": title, "probability": probability})
                break
        else:
            raise ValueError(f"The saved bundle did not emit topic {topic_id} for the sampled titles.")
    return examples


def reproduce_cv(titles, truth, params):
    folds = StratifiedKFold(5, shuffle=True, random_state=42)
    scores = []
    predictions = np.full(len(truth), -1, dtype=int)
    probabilities = np.empty((len(truth), 18))
    fold_numbers = np.zeros(len(truth), dtype=int)
    title_seen_in_train = np.zeros(len(truth), dtype=bool)

    for fold, (train, validation) in enumerate(folds.split(titles, truth), start=1):
        if np.any(fold_numbers[validation]) or np.intersect1d(train, validation).size:
            raise ValueError(f"Invalid split for fold {fold}.")
        model = Pipeline([
            ("v", TfidfVectorizer(
                analyzer="char_wb", ngram_range=(params["nmin"], params["nmax"]),
                sublinear_tf=True, min_df=params["min_df"], lowercase=False,
            )),
            ("c", LogisticRegression(C=params["C"], max_iter=3000, class_weight="balanced")),
        ])
        model.fit(titles[train].tolist(), truth[train])
        if not np.array_equal(model.classes_, np.arange(18)):
            raise ValueError(f"The class order in fold {fold} is invalid.")
        predictions[validation] = model.predict(titles[validation].tolist())
        probabilities[validation] = model.predict_proba(titles[validation].tolist())
        fold_numbers[validation] = fold
        train_titles = set(titles[train])
        title_seen_in_train[validation] = [title in train_titles for title in titles[validation]]
        score = f1_score(truth[validation], predictions[validation], average="weighted")
        scores.append({"fold": fold, "train_n": len(train), "validation_n": len(validation), "weighted_f1": score})
        print(f"Fold {fold}: weighted F1={score:.10f}", flush=True)

    if not np.all(fold_numbers) or not np.array_equal(predictions, probabilities.argmax(axis=1)):
        raise ValueError("Incomplete fold coverage or inconsistent predicted probabilities.")
    return scores, predictions, probabilities, fold_numbers, title_seen_in_train


def main():
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=repo_root)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    repo = args.repo.resolve()
    output_dir = args.output_dir or repo / "results" / "topic_review"

    sys.dont_write_bytecode = True
    sys.path[:0] = [str(repo / "src"), str(repo / "deploy")]
    from linear_np import LinearBundle
    from train_topic import TOPIC_IDS, TOPIC_LABELS, clean

    model_dir = repo / "models" / "topic"
    meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
    bundle = LinearBundle(model_dir)
    ids, labels = read_mapping(repo, TOPIC_LABELS, TOPIC_IDS, bundle, meta)
    data_path = repo / "Subtask2-topic_classification" / "training_news-topic.xlsx"
    frame = pd.read_excel(data_path, dtype={"doc_id": str, "news_title": str, "topic": str})
    if len(frame) != 20000 or set(frame["topic"]) != set(labels) or frame["news_title"].isna().any():
        raise ValueError("The training data must contain 20,000 titles covering all 18 categories.")
    examples = check_bundle(bundle, frame, ids, labels)
    print(f"Verified the PDF mapping and saved bundle for {len(examples)} topic IDs.", flush=True)

    indices = {label: index for index, label in enumerate(labels)}
    titles = frame["news_title"].map(clean).to_numpy()
    truth = frame["topic"].map(indices).to_numpy()
    baseline = meta["cv"]
    archive = json.loads((repo / "results" / "cv_results.json").read_text(encoding="utf-8"))["topic"]
    if baseline != bundle.meta["cv5"] or baseline["folds"] != archive["folds"]:
        raise ValueError("The archived Topic CV folds disagree across the repository files.")

    scores, predictions, probabilities, folds, title_seen = reproduce_cv(titles, truth, baseline["params"])
    for row, archived_score in zip(scores, baseline["folds"]):
        row["archived_weighted_f1"] = archived_score
        row["delta"] = row["weighted_f1"] - archived_score

    wrong = predictions != truth
    class_numbers = np.arange(18)
    precision, recall, per_class_f1, support = precision_recall_fscore_support(
        truth, predictions, labels=class_numbers, zero_division=0,
    )
    matrix = confusion_matrix(truth, predictions, labels=class_numbers)
    per_topic = [
        {"topic_id": topic_id, "label": label, "support": int(support[i]),
         "errors": int(support[i] - matrix[i, i]), "precision": float(precision[i]),
         "recall": float(recall[i]), "f1": float(per_class_f1[i])}
        for i, (topic_id, label) in enumerate(zip(ids, labels))
    ]
    confused = Counter(zip(truth[wrong], predictions[wrong]))
    confusions = [
        {"true_id": ids[i], "predicted_id": ids[j], "count": count}
        for (i, j), count in sorted(confused.items(), key=lambda item: (-item[1], *item[0]))
    ]
    weights = [row["weighted_f1"] for row in scores]
    mean = float(np.mean(weights))
    summary = {
        "dataset_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "versions": {name: version(name) for name in ("scikit-learn", "numpy", "scipy", "pandas", "openpyxl", "pypdf")},
        "cv": {
            "split": {"n_splits": 5, "stratified": True, "shuffle": True, "random_state": 42},
            "params": baseline["params"], "folds": scores, "mean_weighted_f1": mean,
            "std_weighted_f1": float(np.std(weights)), "archived_mean_weighted_f1": baseline["mean"],
            "matches_archived_mean_at_4dp": f"{mean:.4f}" == f"{archive['mean']:.4f}",
        },
        "oof": {
            "n": len(frame), "errors": int(wrong.sum()), "accuracy": float((~wrong).mean()),
            "weighted_f1": f1_score(truth, predictions, average="weighted"),
            "macro_f1": f1_score(truth, predictions, average="macro"),
            "seen_title_rows": int(title_seen.sum()), "seen_title_errors": int((title_seen & wrong).sum()),
            "unseen_title_rows": int((~title_seen).sum()), "unseen_title_errors": int((~title_seen & wrong).sum()),
            "topics": per_topic, "confusions": confusions,
            "confusion_matrix_true_rows_predicted_columns_1_to_18": matrix.tolist(),
        },
        "bundle_examples": examples,
    }

    id_array = np.array(ids)
    best_probability = probabilities[np.arange(len(frame)), predictions]
    probabilities[np.arange(len(frame)), predictions] = -1
    runner_up = probabilities.argmax(axis=1)
    output = frame.rename(columns={"topic": "true_label"}).assign(
        fold=folds, true_topic_id=id_array[truth], predicted_topic_id=id_array[predictions],
        predicted_label=np.array(labels)[predictions], probability=best_probability,
        runner_up_topic_id=id_array[runner_up], runner_up_probability=probabilities.max(axis=1),
        title_seen_in_train=title_seen,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_dir / "oof_predictions.csv", index=False, encoding="utf-8-sig")
    (output_dir / "review_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(f"Mean weighted F1={mean:.10f}. Saved {len(frame)} predictions with {wrong.sum()} errors.", flush=True)


if __name__ == "__main__":
    main()
