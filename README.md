# Baltimore 311 closure times

SE POL 408 final project. This repository reproduces the figures and tables for three Baltimore service request types filed in 2025. The outcome is elapsed time from filing to recorded closure. The city system does not confirm a physical repair date.

## Run the analysis

From the directory containing this README, with Python 3.12 or 3.13 in an activated virtual environment, run:

```sh
python -m pip install -r requirements.txt
python reproduce.py verify
python reproduce.py refit --out ../baltimore-refit
```

**Verify** checks the submitted results without retraining. It independently reconstructs all six EDA tables, six community tables, three cluster tables and two disparity tables. It recalculates model metrics from saved predictions, validates request IDs and folds, and checks agreement between the two independently implemented forest comparisons. Both commands read bundled inputs and can run offline once dependencies are installed.

**Refit** starts with cleared analysis output folders in an isolated copy. It rebuilds the tables and figures above, reruns the baselines, Ridge, random forests and histogram gradient boosting, runs the tract-grouped and no-ACS checks, and regenerates test diagnostics and permutation importance. It evaluates the new predictions against independently fitted forests in the *same* environment. Table and prediction files in the repository are the frozen team submission. Look in the output directory for the new files and `run_summary.json`. Choose a new or empty directory for `--out`. Omitting the option uses a temporary directory.

## Find a result

| Question | Code and evidence |
|---|---|
| Which requests survived cleaning, and who waited longest? | `eda/analyze.py`, `eda/tables/selection_by_type.csv`, `eda/tables/wait_by_sample_and_type.csv`, `eda/figures/01_long_waits.png` |
| Which model should we keep? | `models/run_models.py`, `models/common.py`, `models/results/cv_summary.csv`, `models/results/selection.json` |
| Does splitting by service type help? | `type_comparison/type_models.py` and `type_comparison/results/cv_paired_by_fold.csv`. City streetlights reuse the pooled predictions. |
| Does the finding change across places or without ACS? | `models/results/group_cv.csv` and `models/results/no_acs_cv_summary.csv` |
| Where does the pooled forest miss? | `diagnostics/tables/final_model_error_by_type.csv`, `bge_miss_by_actual_wait.csv` and `permutation_importance_test.csv` in the same folder |
| How do case mix and errors differ by tract type? | Member 4 v2: `diagnostics/reuse_junzhe_clusters.py`, `diagnostics/disparity_by_tract_type.py` and the `wait_by_junzhe_cluster`, `request_mix_by_junzhe_cluster` and `disparity_error_by_tract_type*` tables |

The two modeling folders include the original method specifications and companion notebooks. Open a notebook with its own folder as working directory. Each model fits preprocessing inside training folds. Use the command-line runner to rebuild every component in sequence. The member-level copies of the input data, split manifest and shared functions preserve the original notebook layouts.

For an interactive session, install JupyterLab with `python -m pip install jupyterlab` in the same environment. After a successful `refit --out ../baltimore-refit`, start JupyterLab in that output directory so the notebooks write to a working copy. Run `models/Member2.ipynb` before `type_comparison/Member3.ipynb` to compare predictions produced in the same environment.

## Inputs and boundaries

The frozen Baltimore City 311 extract contains 19,359 requests. Cleaning retained 16,401. Point-in-polygon matching yielded 16,032 requests in 199 Baltimore City census tracts: 7,531 potholes, 8,191 BGE streetlights and 310 City streetlights. The reconstruction used the 2025 Maryland TIGER/Line tract boundaries and the team's 2020–2024 ACS five-year tract estimates. ACS values are retrospective context because that vintage became public in January 2026. [Baltimore 311 source layer](https://services1.arcgis.com/UWYHeuuJISiGmgXx/ArcGIS/rest/services/311_Customer_Service_Requests_2025/FeatureServer/0) · [Census ACS release updates](https://www.census.gov/programs-surveys/acs/news/updates/2026.html)

`data/snapshot.zip` contains reduced raw, clean, matched and tract-level tables. For fields used only to count missingness, the snapshot stores presence indicators. This includes exact coordinates, neighborhood, ZIP, outcome text and the cleaned date strings. The raw table retains dates needed to recompute elapsed time and overdue status. Request IDs and tract IDs allow split membership and predictions to be verified. Keep this request-level course bundle private. The commands begin with the frozen geographic assignments and validate matched counts and average waits by tract. The optional source archive contains the exact coordinates and original boundary files.

To regenerate only the reduced bundle from that independently supplied archive:

```sh
python build_snapshot.py "/path/to/Baltimore_311_reference_experiments.zip" --output rebuilt/snapshot.zip
```

The source archive has SHA-256 `632f5bf5183530909f02056fbb66caac72e05d7c926fd312659d9e11fc0894de`. The runner checks model inputs column-by-column against the reduced matched table before fitting. The separate historical utility `models/prepare_data.py` documents the original point-in-polygon reconstruction from five source ZIPs and requires GeoPandas. It is outside the default analysis path.

## Main findings and reproducibility

The team fixed seed 42, used 12,825 training and 3,207 diagnostic test requests, and compared designs with the same five shuffled training folds. Model choice uses mean log RMSE with a one-standard-error simplicity rule. The previously viewed test set describes errors in days. The within-service-type median baseline had the smallest overall test MAE among the reported comparisons, 11.07 days.

| Metric | Submitted team output | Windows refit with pinned model libraries |
|---|---:|---:|
| Pooled RF mean CV log RMSE | 1.084074 | 1.084053 |
| Type-specific RF mean CV log RMSE | 1.083241 | 1.083311 |
| Pooled RF overall test MAE, days | 11.217809 | 11.218561 |
| Selected reference model | Pooled RF | Pooled RF |

The forest comparison recorded Python 3.13.18, NumPy 2.3.5, pandas 2.2.3 and scikit-learn 1.8.0. The independent Windows refit used Python 3.12.10, the same three model libraries, SciPy 1.16.3 and Matplotlib 3.11.0. The requirements retain the team's Matplotlib 3.10.8. The largest absolute change among the 3,207 pooled test predictions was about 0.34 days. A second check using scikit-learn 1.9.1 gave pooled/split CV log RMSE of 1.083954/1.083279, again selecting the pooled forest. Use the saved predictions to reproduce the precise figures quoted in the presentation.

Of the 1,650 BGE test requests, 236 actually took more than 30 days to close. Their observed average was 121.46 days and their mean prediction was 4.10 days. In Member 4 v2, the three tract clusters contain 118, 70 and 11 tracts. The BGE-only test MAEs across clusters were 20.45, 19.95 and 24.75 days, with just 89 BGE test requests in the last cluster. These differences describe errors and case mix. Operational causes and individual-level fairness require other evidence.
