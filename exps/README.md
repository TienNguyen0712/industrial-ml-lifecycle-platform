# Experiments

Notebooks that worked out the design decisions behind `src/`. They import `src/` (same split, CV folds and
pipelines as `src.train`), so their numbers match the scripts. They were run on Google Colab; locally, install
`requirements-notebooks.txt` and skip the `!pip install` / `!mkdir src` setup cells.

| Notebook | Question | Main finding |
|---|---|---|
| [01_data_inspection](01_data_inspection.ipynb) | What is in the data? | 10,000 cycles, 6 inputs, no missing values or duplicates, 3.39% failures. Synthetic data with rule-based failure modes. |
| [02_error_analysis](02_error_analysis.ipynb) | First baselines | Five models (LR, SVM, RF, gradient boosting, XGBoost) and XGBoost + SMOTE, chosen by ROC-AUC at threshold 0.5. Replaced by cost-based evaluation in 03. |
| [03_cost_calibration_error_analysis](03_cost_calibration_error_analysis.ipynb) | Which threshold, can we trust the probabilities, is A really better than B, where does the model fail? | A cost-optimal threshold (0.063) cuts cost per cycle to 0.1355 vs 0.1585 at 0.5 and 0.68 with no model, but the best threshold moves a lot with the assumed cost of a miss. The forest is already calibrated (ECE 0.0025). No significant cost difference between RF and XGBoost; SMOTE is significantly worse. All 7 missed failures are tool-wear (TWF) or unlabelled failures; every heat, power and overstrain failure is caught. |
| [04_time_split](04_time_split.ipynb) | Does the model hold up on the future? | Row order behaves like simulated time. Training on the first 80% and testing on the last 20%: PR-AUC 0.892 → 0.781 and recall 0.897 → 0.718, so the random split is optimistic. The failure rate halves (3.75% → 1.95%); re-tuning the threshold for it would save only 0.0085 per cycle, and prior correction saves nothing. |
| [05_monitoring](05_monitoring.ipynb) | Does the monitor notice when the world changes? | No false alarms without drift. Cooling, spindle and maintenance drift are caught from inputs before any label (from severity 0.5-0.75); a faulty torque sensor is only caught once labels arrive (cost vs no model 0.191 → 0.363). |

Notebooks 03-05 analyse `rf_eng`, the champion at the time. The current champion, a depth-5 decision tree
(`tree_eng`, 0.1240 per cycle on the random split), was chosen afterwards with `src.train` / `src.compare`; see
the main [README](../README.md#do-we-need-ml-why-the-champion-is-a-depth-5-decision-tree).
