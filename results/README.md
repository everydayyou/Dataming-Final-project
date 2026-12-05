# 5-fold CV results

Stratified 5-fold on the provided training files, `shuffle=True`, `random_state=42`.
Metric: weighted F1 per fold; report mean of the five fold scores.

| Task | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean | Std |
|---|---|---|---|---|---|---|---|
| Sentiment | 0.8420 | 0.8448 | 0.8231 | 0.8260 | 0.8292 | **0.8330** | 0.0087 |
| Topic | 0.9829 | 0.9838 | 0.9861 | 0.9847 | 0.9859 | **0.9847** | 0.0012 |

## Data and pipeline

- Sentiment: 6,466 labelled sentences (4,175 positive / 2,291 negative). Note the brief says 4,200; the actual XLSX contains 6,466 — all rows used.
- Topic: 20,000 titles, 18 classes.
- Sentiment pipeline: `char_wb` 2–5 char n-grams (sublinear TF, `min_df=1`) + balanced logistic regression (`C=8`).
- Topic pipeline: `char_wb` 1–4 char n-grams (sublinear TF, `min_df=2`) + balanced logistic regression (`C=10`).
- No holdout/test labels were seen during model selection. Hyperparameters selected by 5-fold CV on training data only.
- Numpy deployment bundles were checked against the fitted sklearn pipelines on 200 samples each: 0 label mismatches, max |Δprobability| ≤ 8e-8.

## Local API check (CPU)

Startup 0.36 s; throughput 0.78 ms/text (sentiment) and 0.99 ms/text (topic) measured over 300 texts each, excluding HTTP overhead.

Files: `cv_results.csv`, `cv_results.json` (same numbers, machine-readable).
