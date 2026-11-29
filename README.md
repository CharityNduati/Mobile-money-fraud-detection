# Mobile-Money Fraud Detection (PaySim): a complete CRISP-DM project

**Author:** Charity Nduati

A machine-learning project that scores mobile-money transactions for fraud risk, built end to end with the **CRISP-DM** method: business understanding, data understanding, data preparation, modeling, evaluation, and deployment with a monitoring plan.

> **Important:** the data (PaySim) is **synthetic**. It is generated from patterns of a real African mobile-money service, but it is **not** Safaricom or M-Pesa data. The results show how the method behaves, not how real fraud behaves. This is a learning and portfolio project, and the service must **not** be used for real decisions.

## Headline results
| Measure | Result |
|---|---|
| Fraud caught in the untouched test period (final model) | **99.3%** (1,642 of 1,654) with **0** false alarms among 49,632 honest transactions |
| A one-line rule ("amount equals the sender's balance") | 96.5% caught, 0 false alarms. The model catches 46 frauds the rule cannot |
| If fraudsters adapt in a way the model was trained for | Final model 28.2% caught at the fixed threshold (ranking quality PR-AUC 0.87); the rule 0% |
| If fraud changes in a way nobody trained for | Every model fails (3% to 10% caught) |
| Fraud value saved (original test data) | 98.9% (final model) against 82.1% (rule) |
| Packaged service reproduces the evaluation | Yes: exactly 1,642 of 1,654 caught, 0 false alarms |

The most important lessons: PaySim is easy because its fraud follows simple rules; four traps (leaky balance columns, a simulator time pattern, a shortcut rule, a shifting fraud rate) would have inflated the results; the alert threshold is fragile; scores are risk scores, not probabilities; and monitoring needs analyst feedback.

## What is in this package
| Deliverable | File |
|---|---|
| Whole project in one notebook | `notebooks/00_full_project_notebook.ipynb` |
| One notebook per phase | `notebooks/01_...` to `notebooks/05_...` |
| Project report (PDF, 21 pages) | `reports/Fraud_Detection_Report.pdf` |
| Presentation (PowerPoint, 20 slides) | `presentation/Fraud_Detection_Presentation.pptx` |
| One document per phase | `docs/01_business_understanding.md` to `docs/06_deployment.md` |
| Model card | `reports/model_card.md` |
| Final model, threshold, monitoring files | `models/final_model.joblib`, `final_config.json`, `explain_baseline.json`, `monitoring_reference.json` |
| Scoring service, API, dashboard | `src/fraud/service.py`, `app/main.py`, `dashboard/app.py` |
| Packaging | `Dockerfile`, `docker-compose.yml`, `requirements-api.txt`, `deploy/huggingface/README.md` |
| Tests and scripts | `tests/`, `scripts/` |

## Project status
| Phase | Status |
|---|---|
| 1 Business Understanding | Done |
| 2 Data Understanding | Done on the full PaySim file |
| 3 Data Preparation | Done |
| 4 Modeling | Done (rules, logistic regression, boosted trees; XGBoost script to run locally) |
| 5 Evaluation | Done (stress tests, one test run, errors, calibration, explanations, cost) |
| 6 Deployment and monitoring | Done and partly tested (see "What has and has not been run") |

## Get the data
```python
import kagglehub
path = kagglehub.dataset_download("ealaxi/paysim1")   # needs a free Kaggle account
print(path)
```
Copy the CSV into `data/raw/`. The file has over 6 million rows and is not stored in this package. If it is too large for your computer, make a smaller file that keeps every fraud row:
```bash
python scripts/make_sample.py --input data/raw/<file>.csv --output data/sample/paysim_sample.csv --keep 0.10
```
(Use the full file for final evaluation, because sampling raises the fraud rate.)

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export PYTHONPATH=src                                  # Windows PowerShell: $env:PYTHONPATH="src"

pytest -q                                              # all tests (the 2 API tests need FastAPI + httpx)
jupyter notebook notebooks/00_full_project_notebook.ipynb

uvicorn app.main:app --port 8000                       # API; open http://localhost:8000/docs
python scripts/load_test.py --url http://localhost:8000 --requests 500 --concurrency 20
streamlit run dashboard/app.py                         # analyst dashboard
docker build -t fraud-api . && docker run --rm -p 8000:7860 fraud-api
```
To rebuild the monitoring and explanation files after retraining: `python scripts/build_deployment_artifacts.py`. Full deployment guide, pass marks and hosting steps: `docs/06_deployment.md`.

## Project structure
```
data/raw, data/sample    downloaded data (not committed)
notebooks/               00 full project, 01 to 05 one per phase (all with saved outputs)
src/fraud/               data, features, prepare, models, evaluate, stress, explain, service, monitor
app/  dashboard/         FastAPI service, Streamlit dashboard
scripts/                 sampling, demo data, XGBoost, deployment artifacts, load test
models/  reports/        final model and files, model card, project report
presentation/            PowerPoint deck
docs/                    one findings document per phase
deploy/                  Hugging Face Spaces template
tests/                   automated tests (leakage, metrics, stress test, service, monitoring, load test)
```

## How the solution works
1. **Scope:** only TRANSFER and CASH_OUT are scored (all the fraud is there); other types return NOT_SCORED.
2. **Features:** only information known before approval (type, amount, balances before the transaction, and simple ratios and flags). New balances are never used.
3. **Model:** class-weighted gradient-boosted trees trained with some "adapted" frauds so it does not depend on one pattern, with an alert threshold held in a configuration file.
4. **Output:** a risk score, an ALERT or PASS decision, plain-language reasons and score drivers. The score is not a probability.
5. **Monitoring:** alert rate, score and input drift (PSI), alert pattern mix, and (needed in practice) confirmed-fraud feedback from analysts.

## What has and has not been run
| Part | Status |
|---|---|
| Scoring logic, validation, explanations, monitoring | **Tested** (24 tests pass) and used on the real data |
| Load-test script | **Tested** against a stand-in server that calls the real scorer |
| FastAPI app and its 2 API tests | Written and syntax-checked; **not run** (FastAPI was not installable in the build environment) |
| Streamlit dashboard | Written and syntax-checked; **not run** |
| Docker image, docker-compose, Hugging Face template | Written; **not built or deployed** |
| XGBoost script and MLflow tracking | Written; **not run** (gradient boosting results use scikit-learn's histogram implementation) |

Please run the items marked "not run" on your own computer and fix anything that fails before you publish the project.

## Limitations
- Synthetic data: scores are optimistic and the data is not from Safaricom or M-Pesa.
- Fraud can adapt: changes nobody trained for defeated every model tested.
- The alert threshold is fragile (three test frauds sit within 0.0000003 of it); set it with a margin and re-check on fresh data.
- Scores are risk scores, not probabilities.
- Only 21 hard frauds in validation and 58 in test, so scores on them are very uncertain.
- Monitoring without labels can warn but cannot measure recall.

## Dataset citation
E. A. Lopez-Rojas, A. Elmir and S. Axelsson, "PaySim: A financial mobile money simulator for fraud detection", 28th European Modeling and Simulation Symposium (EMSS), 2016.

## Tools
Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, joblib; FastAPI, Uvicorn, Pydantic, Streamlit and Docker (deployment layer); XGBoost and MLflow (optional, local).

## Author
**Charity Nduati**
