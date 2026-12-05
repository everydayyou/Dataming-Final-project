# MDS5020 Group Project — financial news text mining

## Assignment

Two pipelines over `news_title`, each deployed as a JSON/UTF-8 HTTP POST endpoint on port 5020:

| Task | Input | Output | Training file |
|---|---|---|---|
| Sentiment | English news sentence | `{"sentiment": -1\|1, "probability": float}` | `training_news-sentiment.xlsx` (6,466 rows; PDF states 4,200 — used the actual file) |
| Topic | Chinese announcement title | `{"topic": "1".."18", "probability": float}` | `training_news-topic.xlsx` (20,000 rows, 18 classes) |

Constraints: image ≤ 4 GB, container RAM ≤ 900 MB, no GPU / no Internet at runtime, models loaded at start-up.

## Selected pipelines & 5-fold CV

Stratified 5-fold, `shuffle=True`, `random_state=42`; metric = mean of per-fold weighted F1.

| Task | Pipeline | CV weighted F1 |
|---|---|---|
| Sentiment | `TfidfVectorizer(analyzer='char_wb', ngram_range=(2,5), sublinear_tf=True, min_df=1)` + `LogisticRegression(C=8, class_weight='balanced')` | **0.8330 ± 0.0087** |
| Topic | `TfidfVectorizer(analyzer='char_wb', ngram_range=(1,4), sublinear_tf=True, min_df=2)` + `LogisticRegression(C=10, class_weight='balanced')` | **0.9847 ± 0.0012** |

Per-fold scores and machine-readable summary: `results/cv_results.csv`, `results/cv_results.json`.
Selection evidence: `src/baseline_sweep.py`, `src/sent_sweep2.py`, `src/train_topic.py` (logs/JSON in `E:\workbuddystorage\MDS5020-Group Project\`).
A fine-tuned FinBERT linear probe reached only 0.809 CV F1 on this short-sentence corpus, so the lexical models were kept. No test data or labels were used for tuning.

## Layout

- `src/` — training, CV, export and verification scripts
- `models/sentiment/`, `models/topic/` — exported numpy bundles + fitted sklearn pipelines
- `deploy/` — API service (`linear_np.py`, `serve.py`), `Dockerfile`, `requirements.txt`
- `results/` — CV summary

## Local test

```bash
cd "D:/作业/Data Mining/期末作业/MDS5020-Group Project"
MODEL_DIR="D:/作业/Data Mining/期末作业/MDS5020-Group Project/models" \
  /e/python/python deploy/serve.py          # listens on :5020
```

```bash
curl -X POST http://127.0.0.1:5020/predict_sentiment \
  -H "Content-Type: application/json" \
  -d '{"news_text":"Zinc surges 12 pct after Glencore cuts output"}'
curl -X POST http://127.0.0.1:5020/predict_topic \
  -H "Content-Type: application/json" \
  -d '{"news_text":"奇德新材:独立董事候选人声明-谢泓"}'
```

## Docker image / ACR

Docker is not installed on this machine. On a Docker host, from the project root:

```bash
docker build -f deploy/Dockerfile -t <registry.cn-<region>.aliyuncs.com>/<namespace>/<repo>:latest .
docker push <registry.cn-<region>.aliyuncs.com>/<namespace>/<repo>:latest
docker pull <registry.cn-<region>.aliyuncs.com>/<namespace>/<repo>:latest   # optional check
```

The pushed URL is the model deliverable. Need: Docker Desktop/Engine, Alibaba Cloud account, public ACR namespace + repository, and `docker login`.

## Collaboration

- Clone: `git clone <repo-url>`
- One branch per task, e.g. `git checkout -b topic-review`, `git checkout -b docker-acr`.
- Keep `master` stable. Push your branch, open a Pull Request, and let another member review before merging.
- Run checks before committing: `MODEL_DIR="$PWD/models" /e/python/python deploy/test_api.py`.
- Do not commit credentials, ACR tokens, or the completed student-ID form to a **public** repo. Keep the repo private and add members as collaborators.

## Team & division of work

| Role | Member | Student ID | Duties | Status |
|---|---|---|---|---|
| Coordination + sentiment model | 何浩东 | 226040345 | Subtask 1: data understanding, TF-IDF + LogisticRegression, 5-fold CV (weighted F1 0.8330), reproducible training code and verification | Done, pushed |
| Topic model review | Member B (TBD) | TBD | Subtask 2: verify 18-class label / topic-ID mapping, confirm 5-fold CV (weighted F1 0.9847), error analysis | Model ready; review pending |
| Deployment | Member C (TBD) | TBD | Dockerfile, numpy FastAPI service, ACR image build/push, container endpoint and resource tests (port 5020, RAM ≤ 900 MB, no GPU/internet) | Code ready; blocked on Docker + ACR |
| Reporting & submission | Member D (TBD) | TBD | Aggregate CV results, fill duty form, organise Peer Evaluation, prepare Blackboard submission | CV files ready; form pending |

The editable form is `Job Duty Allocation_Form_draft.xlsx` (original template `Job Duty Allocation_Form.xlsx` left untouched). Fill in Group ID and the three missing names / student IDs before submission. Duties are already filled in and match the actual work; **Peer Evaluation is cross-checked by the instructor**, so keep the form consistent with what each member really did.

## Outstanding items

| Item | Owner | Deadline |
|---|---|---|
| Docker image + public ACR URL (model deliverable) | Member C | 15 Dec |
| Duty form: Group ID + 3 names / IDs | Member D | 15 Dec |
| Peer Evaluation questionnaire | All members | 20 Dec |
| Final Blackboard submission | Member D | as announced |
