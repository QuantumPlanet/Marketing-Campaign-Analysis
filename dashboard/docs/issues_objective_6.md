# Issues — Objective 6 Integration

## Context

- **Project**: ARIN7102 Group Project — Marketing Campaign Analysis
- **Objective**: (6) Integrated Dashboard + Chatbot integrating the five teammates' models
- **Owner**: Objective 6 module

## Design Decisions

| Decision | Choice | Rationale |
|---|---|---|
| Dashboard framework | Streamlit | Rapid prototyping, Python-native, zero front-end code |
| Chatbot LLM | DeepSeek (Chat Completions) | OpenAI-compatible SDK; strong tool-calling support; API key provided by team |
| Heavyweight models integration | Separate FastAPI services | Isolates GPU memory; prevents Streamlit reload from destroying model state |
| Lightweight models integration | Direct import (topic/keyword) or lookup CSV (trend) | Avoids 4× API overhead for page renders that don't need live inference |
| Trend prediction | Pre-computed CSV from report | Wang Yining's notebooks are non-deployable; parsing the txt is fast and deterministic |
| ABSA API | New wrapper (`services/absa_api.py`) | Chan Jinhong had no API; we wrap his model weights in a FastAPI without touching his files |

## File Change Log

### New files created (all under `dashboard/`)

| File | Purpose |
|---|---|
| `__init__.py` | Package root |
| `paths.py` | Centralised filesystem paths & env var resolvers |
| `logger.py` | Structured logger used by all modules |
| `requirements.txt` | pip dependencies for this module |
| `.env.example` | Template for secrets & config |
| `README.md` | User-facing setup + launch guide |
| `etl/load_posts.py` | xlsx → parquet ETL + smoke test |
| `etl/parse_trend_report.py` | txt → CSV + JSON ETL |
| `etl/enrich_with_ai.py` | Offline AI enrichment of all posts |
| `services/absa_api.py` | FastAPI wrapper for Chan Jinhong's DistilBERT ABSA |
| `services/start_all.ps1` | One-click launch for all 4 APIs |
| `services/stop_all.ps1` | Companion stop script |
| `dashboard/app.py` | Streamlit home page |
| `dashboard/components/api_clients.py` | HTTP clients with retry/fallback for 4 APIs |
| `dashboard/components/charts.py` | Reusable Plotly chart builders |
| `dashboard/components/data_loader.py` | Streamlit-cached parquet/CSV loaders |
| `dashboard/pages/1_Brand_Deep_Dive.py` | Brand time-series + keyword cloud |
| `dashboard/pages/2_Campaign_Analysis.py` | Campaign phase + heatmap |
| `dashboard/pages/3_Product_Aspect.py` | ABSA aspect bar charts |
| `dashboard/pages/4_Risk_Opportunity.py` | Risk/opportunity from trend CSV |
| `dashboard/pages/5_Topic_Explorer.py` | Topic distribution + live classify |
| `dashboard/pages/6_Free_Text_Analyzer.py` | All 4 models in parallel |
| `dashboard/pages/7_Strategy_Plan.py` | Rule-based strategy report viewer |
| `dashboard/pages/8_Chatbot.py` | DeepSeek chatbot with tool calling |
| `strategy/rules_engine.py` | Markdown strategy plan generator |
| `chatbot/deepseek_client.py` | DeepSeek tool-calling loop |
| `chatbot/tools.py` | 5 tool schemas + handlers |
| `data/social_posts.parquet` | *(generated)* 12000 rows from xlsx |
| `data/trend_combinations.csv` | *(generated)* 11765 parsed combinations |
| `data/trend_summary.json` | *(generated)* model metrics + thresholds |

### Teammate files modified
**None.** We never touch the five teammates' source files.

## Known Limitations / Future Work

1. **DEEPSEEK_API_KEY** must be set in the user/machine environment before Chatbot page works. Instructions in README.
2. **social_posts_enriched.parquet** is not pre-generated (it takes ~30 min on CPU). Strategy Plan works without it by falling back to the base parquet. Run `enrich_with_ai.py` manually to generate.
3. Teammate APIs (8001, 8002, 8003) must be started before pages that call them can show live results. Pages degrade gracefully if APIs are offline.
4. Python 3.14 (arin7102 env) is non-standard; if any package breaks, downgrade the env to Python 3.10.

## Test Evidence

Verified in the `arin7102` conda environment (Python 3.14, torch 2.11, CUDA 12.7):

- `etl/load_posts.py` — 12,000 rows loaded, smoke test passed
- `etl/parse_trend_report.py` — 11,765 combinations parsed (5,995 HIGH_RISK + 5,770 HIGH_OPPORTUNITY)
- `services/absa_api.py` — CUDA inference confirmed (positive review → Positive, battery complaint → Neutral)
- All module imports pass (no circular imports, no missing dependencies)
- `strategy/rules_engine.py` — 4,065-char report generated in < 1s
- Tool handlers `get_brand_trend`, `get_top_combinations`, `suggest_strategy` — all return correct data
