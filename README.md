# Industrial ML lifecycle platform

[![CI](https://github.com/TienNguyen0712/industrial-ml-lifecycle-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/TienNguyen0712/industrial-ml-lifecycle-platform/actions/workflows/ci.yml)
![Python 3.13](https://img.shields.io/badge/python-3.13-blue)
![MLflow](https://img.shields.io/badge/MLflow-3.18-0194E2)
[![Ruff](https://img.shields.io/badge/lint-ruff-D7FF64)](https://github.com/astral-sh/ruff)

Predict machine failures from sensor readings (AI4I 2020 Predictive Maintenance dataset, 10,000 cycles,
~3.4% failures) and take the model through its lifecycle with MLflow: cost-aware training, evaluation with
confidence intervals, model registry with aliases, and REST serving.

## Project layout

```
src/
  data.py            load + cache the dataset, the single train/test split used everywhere
  features.py        physics-based features from the AI4I failure rules (temp diff, power, strain)
  model.py           candidates (tree_eng, rf_eng, xgb_eng, rule baselines, ...) + MLflow pyfunc wrapper
  rules.py           physics-rule baselines from the AI4I documentation (do we need ML?)
  evaluation.py      cost matrix, cost-optimal threshold, calibration, bootstrap CIs, McNemar
  train.py           CV on train -> threshold -> fit -> score test once -> log + register in MLflow
  compare.py         paired bootstrap + McNemar between runs: is B really better than A?
  promote.py         list registered versions, move the `champion` alias
  api.py             FastAPI service: /health, /predict (with SHAP reasons), /predict/batch
  explain.py         top-k SHAP reasons per prediction for the tree pipelines
  batch_predict.py   offline scoring of a CSV file, chunk by chunk
  export_model.py    copy the champion model out of MLflow into model_export/ for the Docker image
  predict_client.py  call a model served with `mlflow models serve` over HTTP
  simulate_drift.py  drift scenarios (cooling, spindle wear, maintenance lapse, ...) with physics-based labels
  monitoring.py      data / prediction / performance drift checks -> JSON report + alerts (+ Evidently HTML)
  prediction_log.py  every API prediction logged with a request_id; late labels joined back on it
  retrain.py         champion/challenger retraining with a paired-bootstrap promotion gate
exps/
  01_data_inspection.ipynb                  EDA
  02_error_analysis.ipynb                   first baselines (5 models + SMOTE, ROC-AUC tuning)
  03_cost_calibration_error_analysis.ipynb  cost-based threshold, calibration, CIs, errors, SHAP
  04_time_split.ipynb                       train on the past, score the future; prior shift; walk-forward
  05_monitoring.ipynb                       drift scenarios, severity sweep, alerts before/after labels
tests/               pytest suite (unit + one end-to-end MLflow round trip, marked slow)
data/ai4i2020.csv    cached dataset (downloaded from UCI on first use if missing)
```

## Setup

Python 3.13.

```bash
python -m venv venv
source venv/Scripts/activate      # Windows Git Bash; PowerShell: venv\Scripts\Activate.ps1; Linux/macOS: venv/bin/activate
pip install -r requirements.txt    # training only
# requirements-serve.txt: + API (FastAPI, uvicorn, shap) | requirements-dev.txt: + tests and lint
# requirements-notebooks.txt: + notebooks in exps/
```

All commands below run from the project root. Code under `src/` is a package, so scripts are started with
`python -m src.<name>`, not `python src/<name>.py`.

## Train and compare

```bash
python -m src.train --model tree_eng --alias champion     # train, register, point `champion` at it
python -m src.train --model rf_eng --calibration isotonic
python -m src.train --model xgb_eng
python -m src.train --model xgb_raw_smote                 # notebook 02 baseline
python -m src.compare                                     # paired comparison of the latest runs
python -m src.promote                                     # list versions; --version N moves `champion`
```

The decision threshold minimises expected cost on out-of-fold predictions of the training set. Default cost
matrix: a missed failure costs 20 inspections, a false alarm costs 1 (`--cost-fn`, `--cost-fp` to change).
Two train/test splits (`--split`):
- `random` (default): stratified 80/20, used for model selection.
- `time`: first 80% of rows train, last 20% test. The dataset has no timestamp, but row order behaves like
  (simulated) time: air temperature is a random walk and tool wear grows until each tool change. The failure
  rate falls from 3.75% to 1.95% in the last block, so this split also tests robustness to prior shift.

```bash
python -m src.train --model tree_eng --split time --no-register
python -m src.train --model xgb_eng --split time --no-register
python -m src.compare --split time
```

## Do we need ML? (why the champion is a depth-5 decision tree)

The AI4I documentation defines three of the five failure modes as rules on the sensors (heat dissipation,
power, overstrain), and those rules reproduce the dataset labels on all 10,000 rows. So before trusting a
300-tree forest, the forest has to beat the physics. `src/rules.py` adds four baselines that go through the
same pipeline (CV threshold, bootstrap CIs, registry):

| Model | What it is | Cost / cycle, random split | Cost / cycle, time split |
|---|---|---|---|
| `rules` | documented rules only, no learning | 0.1385 | 0.1240 |
| `rules_twf` | rules + flag every cycle in the 200-240 min tool-wear window | 0.1365 | **0.0800** |
| `tree_eng` | decision tree, depth 5, on physics features; must find the thresholds itself | **0.1240** | 0.0820 |
| `rules_rf` | rules first, random forest trained on the rows the rules do not explain | 0.1405 | 0.1240 |
| `rf_eng` | random forest, 300 trees (previous champion) | 0.1355 | 0.1300 |
| `xgb_eng` | XGBoost | 0.1440 | 0.1245 |
| `xgb_raw_smote` | XGBoost + SMOTE on raw inputs (notebook 02) | 0.1720 | - |

No-model cost (never flag): 0.68 (random split) and 0.39 (time split). Cost: missed failure = 20, alarm = 1.

What the paired bootstrap (`python -m src.compare`) says:
- **Random split:** no model is significantly cheaper than any other, except that the SMOTE baseline is
  significantly worse (cost +0.048, 95% CI [0.007, 0.098]). The rules alone, with nothing learned, are
  statistically indistinguishable from the random forest.
- **Time split (train on the past, score the future):** `rules_twf` is significantly cheaper than `rf_eng`
  (-0.050, CI [-0.108, -0.0005], barely) and `xgb_eng` (-0.045, CI [-0.095, -0.003]). `tree_eng` is within noise of
  `rules_twf`.

Decision: **`tree_eng` is the champion.** It has the lowest cost on the random split, is within noise of the best
model on the time split, rediscovers the documented thresholds without being told them, is readable end to end,
and serves at about half the latency of the forest. `rules_twf` wins on the time split but needs the rules in
advance and cannot rank risk (PR-AUC 0.27), so it stays as the baseline every new model must beat.

Caveats: `rules` has precision 1.0 because the same rules generated the labels; on real equipment thresholds
are unknown and noisy, which is where learned models earn their place. The test sets hold 68 (random) and 39
(time) failures, so every interval above is wide.

Runs are tracked in `mlflow.db` (SQLite) with artifacts in `mlartifacts/`. Browse them with:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

## Tests and CI

```bash
pip install -r requirements-dev.txt
ruff check .
pytest -m "not slow"     # unit tests: data split, features, cost/threshold/calibration/bootstrap maths, pipelines
pytest -m slow           # end-to-end: train -> register -> load the model in a clean process and predict
```

GitHub Actions (`.github/workflows/ci.yml`) runs lint, unit tests and the end-to-end test on every push to
`main` and every pull request. The end-to-end test uses a temporary MLflow store, so it never touches
`mlflow.db` or `mlartifacts/`.

## REST API (FastAPI)

```bash
pip install -r requirements-serve.txt
uvicorn src.api:app --port 8000          # serves models:/machine-failure-classifier@champion from mlflow.db
```

Interactive docs at http://127.0.0.1:8000/docs. Example:

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
  -d '{"type":"L","air_temperature":302.5,"process_temperature":310.8,"rotational_speed":1320,"torque":55.0,"tool_wear":90}'
```

The response has the failure probability, the decision at the model's cost-based threshold, the model version
and the three features that pushed the prediction most (SHAP; probability units for scikit-learn trees and
forests, log-odds for XGBoost; calibrated models and rule baselines are served without reasons). Inputs are
validated (machine type L/M/H, physical ranges, no unknown fields) and rejected with HTTP 422.
`/predict/batch` takes up to 10,000 readings. Example reasons for the reading above: `Temp diff` 8.3 K and
`Rotational speed` 1320 rpm, exactly the documented heat-dissipation failure condition (< 8.6 K and < 1380 rpm).

Latency, measured locally (Windows laptop, one uvicorn worker, 100 requests):

| Champion | Single reading p50 / p95 | With SHAP reasons p50 / p95 | 1,000-reading batch p50 |
|---|---|---|---|
| `tree_eng` (current) | 35 / 154 ms | 62 / 83 ms | 54 ms |
| `rf_eng`, 300 trees, `n_jobs=1` | 66 / 115 ms | - | 98 ms |
| `rf_eng`, 300 trees, `n_jobs=-1` | 213 / 408 ms | - | - |

Serving forces `n_jobs=1` on models that have it: with the training setting, thread-pool start-up per request
dominated latency.

Offline batch scoring of a CSV (extra columns such as ids are kept):

```bash
python -m src.batch_predict --input new_readings.csv --output scored.csv
```

## Docker

The image ships the model files, not the MLflow store (the store records absolute host paths).

```bash
python -m src.export_model                    # champion -> model_export/ (+ model_info.json)
docker build -t machine-failure-api .
docker run --rm -p 8000:8000 -v "$PWD/prediction_logs:/app/prediction_logs" machine-failure-api
```

The volume keeps the prediction log outside the container, so monitoring and retraining can read it.

CI builds this image from a freshly trained model and calls `/health` and `/predict` on the running container.

## Monitoring

```bash
python -m src.simulate_drift --scenario cooling_degradation        # writes monitoring_data/reference.csv + current_*.csv
python -m src.monitoring --reference monitoring_data/reference.csv \
    --current monitoring_data/current_cooling_degradation.csv --out reports/cooling.json --html
```

The monitor compares a production batch with a reference window:
- **Data drift** per input: PSI + Kolmogorov-Smirnov (numeric), PSI + chi-square (machine type). A feature
  drifts when the shift is clear *and* large (PSI > 0.2, or p < 0.01 with effect size > 0.1). An alert fires
  when more than 30% of inputs drift or any single input shifts severely (PSI > 0.5).
- **Prediction drift**: PSI of the predicted probability and the alarm rate (share flagged for inspection).
- **Performance**, once labels arrive: recall, and expected cost *relative to the no-model cost*. Raw cost
  rises whenever more machines really fail, even with a perfect model; the ratio only rises when the model
  gets worse. (The first version alerted on raw cost and raised a false "model degraded" alert in every
  scenario with more failures.)

The `--html` Evidently report is optional: evidently 0.7.23 does not import with pandas 3.1, in which case the
monitor prints that it skipped the HTML and carries on. Alerts are written to the JSON report; `--fail-on-alert`
exits with code 2 so a scheduler can trigger a retraining or review job. Drift scenarios re-derive the HDF / PWF /
OSF labels from the AI4I rules (they match the dataset labels on all 10,000 rows), so the simulated "truth"
follows the physics.

Results with the `tree_eng` champion (1,000-row batches):

| Scenario | Alerts before labels | Alerts after labels | Recall |
|---|---|---|---|
| none | - | - | 0.97 -> 0.94 |
| cooling_degradation | data drift (air temp), prediction drift | - | 0.97 -> 0.94 |
| spindle_wear | data drift (speed, torque) | - | 0.97 -> 0.98 |
| maintenance_lapse | data drift (tool wear), alarm rate x2.6 | - | 0.97 -> 1.00 |
| product_mix | data drift (machine type) | - | 0.97 -> 0.93 |
| sensor_fault | - | cost vs no-model 0.175 -> 0.332 | 0.97 -> 0.85 |

The sensor fault is the only scenario where the model really degrades, and it is invisible until labels
arrive: noise on 30% of torque readings barely moves the torque distribution. Every other scenario changes the
inputs but not the physics, so the model keeps working.

### Prediction log and retraining

Every API prediction is appended to `prediction_logs/predictions_YYYY-MM-DD.csv` with a `request_id`, which the
API returns. When outcomes are confirmed, a `request_id,Machine failure` CSV is joined back:

```bash
python -m src.monitoring --reference monitoring_data/reference.csv --current prediction_logs --labels labels.csv
python -m src.retrain --labelled prediction_logs --labels labels.csv            # or a labelled CSV:
python -m src.retrain --labelled monitoring_data/current_cooling_degradation.csv --dry-run
```

`src/retrain.py` closes the loop: monitor -> (no alert: stop) -> train a challenger on the original training rows
plus the older half of the labelled production rows -> score champion and challenger on the newer half ->
**promote only if the challenger is significantly cheaper** (paired bootstrap, 95% CI of the cost difference
below 0). The challenger is always registered under the alias `challenger` for audit; the decision is logged as
an MLflow run and `reports/retrain_decision.json`.

What it decided with the `tree_eng` champion: `none` -> no alert, no retraining. `cooling_degradation` and
`spindle_wear` -> alerts, challenger trained, **identical decisions on all 500 evaluation rows**, champion kept.
The drift moved the inputs, not the failure rules the tree had already learned, so retraining had nothing to fix.
An alert is a reason to investigate, not an automatic retrain.

## Serve with MLflow's built-in server (alternative)

```bash
export MLFLOW_TRACKING_URI=sqlite:///mlflow.db          # PowerShell: $env:MLFLOW_TRACKING_URI="sqlite:///mlflow.db"
mlflow models serve -m "models:/machine-failure-classifier@champion" -p 5001 --env-manager local
python -m src.predict_client                            # in a second terminal
```

`--env-manager local` serves with the current venv instead of building a new environment. After moving the
`champion` alias, restart the server so it loads the new version.

## Notes

- Model versions registered before the move to `src.*` imports (versions 1-3 in the existing `mlflow.db`)
  pickled references to top-level modules `model` / `features` and cannot be loaded by the server. Retrain,
  or start from a clean store by deleting `mlflow.db` and `mlartifacts/` (both are git-ignored).
- Design decisions (cost matrix, threshold, calibration, model choice, known limits such as tool-wear
  failures) are worked out in notebook 03; its last section is the draft for this README.
