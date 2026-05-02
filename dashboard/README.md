# Objective 6 — Integrated Marketing Campaign Dashboard & Chatbot

This directory is the deliverable for Project Objective (6) of the ARIN7102 group project.
It integrates the work of the five teammates into a single Streamlit dashboard plus a DeepSeek-powered chatbot.

| Module | Owner | Port | Integration |
|---|---|---:|---|
| Keyword Extraction (TF-IDF / TextRank / KeyBERT) | Fan Zeyu | 8001 | HTTP |
| Topic Classification (6 classes) | Liu Yujia | 8002 | HTTP |
| Sentiment Analysis (hybrid logistic regression, 6 business scores) | Xu Zhiyao | 8003 | HTTP |
| ABSA (DistilBERT, aspect-level sentiment) | Chan Jinhong | 8004 | HTTP (wrapper added by this module) |
| Trend / Risk Prediction | Wang Yining | --- | Pre-computed CSV lookup |
| Dashboard + Chatbot | You | 8501 | Streamlit |

Full architectural rationale and design decisions are captured in [`docs/issues_objective_6.md`](docs/issues_objective_6.md).

---

## Prerequisites

1. **Conda env `arin7102`** with Python 3.14 and CUDA-enabled PyTorch already installed.
   Default interpreter path: `D:\Software\Anaconda\anaconda3\envs\arin7102\python.exe`.
   Override via `$env:DASHBOARD_PYTHON = "C:\path\to\python.exe"` before running the scripts.
2. **`DEEPSEEK_API_KEY`** saved in `dashboard\.env` (already configured).
3. **Model files in place** (already verified):
   - `7102_Thematic Categorization - Liu Yujia\models\best_topic_model.joblib`
   - `7102GroupProject - Xu Zhiyao\artifacts\transformer_sentiment_model\`
   - `DistilBERT - Chan Jinhong\best_absa_model.bin`
4. **Preprocessed data** in `dashboard\data\`:
   - `social_posts.parquet`, `trend_combinations.csv`, `trend_summary.json` (already generated).

---

## How to run the whole thing (step-by-step)

Open **two PowerShell windows** in the project root:
`D:\Master\Sem2\ARIN7102\group project`

### Window 1 - Start the four FastAPI services

```powershell
powershell -ExecutionPolicy Bypass -File dashboard\services\start_all.ps1
```

What happens:
1. Launches 4 `uvicorn` processes (hidden windows) on ports **8001, 8002, 8003, 8004**.
2. Writes logs to `dashboard\logs\<port>_stdout.log` and `<port>_stderr.log`.
3. Writes PIDs to `dashboard\logs\pid_<port>.txt`.
4. Polls each `/health` endpoint every 4s. First run can take **up to 10 min** because HuggingFace model weights are downloaded on first import (KeyBERT, RoBERTa tokenizer, DistilBERT). Subsequent runs are ~30s.
5. Prints `All 4 services healthy.` when done.

If you see the "Timeout" warning, check the stderr log printed at the end, then re-run.

### Window 2 - Start the Streamlit dashboard

```powershell
conda activate arin7102
cd "D:\Master\Sem2\ARIN7102\group project"
streamlit run dashboard\dashboard\app.py
```

Then open <http://localhost:8501>.

> `app.py` and every page self-bootstrap their import path, so you do **not** need to set `PYTHONPATH` manually. Just make sure the current directory is the repo root when running `streamlit run`.

### When you are done - Stop everything

```powershell
powershell -ExecutionPolicy Bypass -File dashboard\services\stop_all.ps1
```

Stop Streamlit with `Ctrl+C` in Window 2.

---

## Dashboard pages

1. **Home** - KPIs + global filters + API health check button
2. **Brand Deep Dive** - time-series / platform mix / keyword cloud (calls Keyword API)
3. **Campaign Analysis** - campaign-phase funnel / engagement heatmap / metrics table
4. **Product & Aspect** - per-aspect sentiment (calls ABSA API), product comparison
5. **Risk / Opportunity** - top combinations from Wang Yining's trend report
6. **Topic Explorer** - 6 topics with brand/campaign filters (calls Topic API)
7. **Free Text Analyzer** - paste any text, all 4 models fire in parallel
8. **Strategy Plan** - rule-based marketing plan generator with download
9. **Chatbot** - DeepSeek chat with function-calling across all tools

---

## Rebuilding the data (only if raw files change)

The processed files in `data/` are already present. If you ever need to rebuild from scratch:

```powershell
conda activate arin7102
$env:PYTHONPATH = "D:\Master\Sem2\ARIN7102\group project"
cd "D:\Master\Sem2\ARIN7102\group project"

python -m dashboard.etl.load_posts
python -m dashboard.etl.parse_trend_report
```

Optional (not required for the dashboard; needs all 4 APIs up):

```powershell
python -m dashboard.etl.enrich_with_ai --sample 1000
```

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `start_all.ps1` fails with "Python interpreter not found" | Set `$env:DASHBOARD_PYTHON` to your Python path before running. |
| A service shows "Timeout" | Run `Get-Content dashboard\logs\<port>_stderr.log -Tail 40` and look at the traceback. |
| Chatbot says "DEEPSEEK_API_KEY not set" | Make sure `dashboard\.env` exists and contains a valid `DEEPSEEK_API_KEY=sk-...` line. |
| Port 8001-8004 already in use | Run `stop_all.ps1` first, or `Stop-Process -Id (Get-NetTCPConnection -LocalPort 8001).OwningProcess`. |
| `ModuleNotFoundError: No module named 'dashboard'` | You are running Streamlit from the wrong directory. `cd` to the project root first (`D:\Master\Sem2\ARIN7102\group project`), then run `streamlit run dashboard\dashboard\app.py`. |
| Streamlit shows "No data" | The parquet / csv files in `data/` are missing. Re-run the ETL commands above. |
| First launch is very slow | Expected: HuggingFace caches `sentence-transformers/all-MiniLM-L6-v2`, `distilbert-base-uncased`, `cardiffnlp/twitter-roberta-base-sentiment-latest` on first use (~2-4 GB total). |

See [`docs/issues_objective_6.md`](docs/issues_objective_6.md) for a fuller FAQ.
