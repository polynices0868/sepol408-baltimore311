# Baltimore 311 Closure Times

**Group 2 | SE POL 408 final project**

We studied time to closure for pothole, BGE streetlight and city streetlight requests filed with Baltimore 311 in 2025. We measured time from filing to the city's recorded closure. The records do not establish when a repair crew finished the work.

## Get the data

Download and extract the [project ZIP](https://github.com/polynices0868/sepol408-baltimore311/archive/refs/heads/main.zip), clone this repository, or extract the submitted code ZIP. Open the folder containing this README. All three copies include the same inputs: `data/snapshot.zip` contains the frozen 311 and census tables, and each notebook's `data/` folder contains its model input and split assignments. The analysis reads these local files directly. The original data sources are listed under **Data and public access** below.

## Run the notebooks in order

Use a fresh working copy because the notebooks write tables and figures into their own folders. From the folder containing this README, activate a Python 3.12 or 3.13 environment and run:

```sh
python -m pip install -r requirements.txt jupyterlab
python -m jupyterlab
```

The requirements file pins NumPy, pandas, SciPy, scikit-learn and Matplotlib. In JupyterLab, use a kernel from the same environment. Open each notebook from its own folder, choose **Restart Kernel and Run All Cells**, and let it finish before opening the next one.

1. [Pooled models and baselines](models/Member2.ipynb) runs from `models/`. It builds the shared folds, fits and compares models, and writes the predictions and checks to `models/results/`.
2. [Forests by service type](type_comparison/Member3.ipynb) runs from `type_comparison/`. It fits the service-specific forests and compares their predictions with the results from the first notebook.

## Check or rebuild the full project

To check the submitted numbers or rebuild the analysis including the descriptive tables and community diagnostics, run these commands from the folder containing this README:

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
| Which requests were included, and which stayed open longest? | `eda/analyze.py`, `eda/tables/selection_by_type.csv`, `eda/tables/wait_by_sample_and_type.csv`, `eda/figures/01_long_waits.png` |
| Which model should we keep? | `models/run_models.py`, `models/common.py`, `models/results/cv_summary.csv`, `models/results/selection.json` |
| Does splitting by service type help? | `type_comparison/type_models.py` and `type_comparison/results/cv_paired_by_fold.csv`. City streetlights reuse the pooled predictions. |
| Does the finding change across places or without ACS? | `models/results/group_cv.csv` and `models/results/no_acs_cv_summary.csv` |
| Where does the pooled forest miss? | `diagnostics/tables/final_model_error_by_type.csv`, `bge_miss_by_actual_wait.csv` and `permutation_importance_test.csv` in the same folder |
| How do the mix of requests and model errors differ across tract groups? | `diagnostics/reuse_junzhe_clusters.py`, `diagnostics/disparity_by_tract_type.py` and the `wait_by_junzhe_cluster`, `request_mix_by_junzhe_cluster` and `disparity_error_by_tract_type*` tables |

Both modeling folders include the original method specifications. Each model fits preprocessing inside its training fold.

## Data and public access

The frozen Baltimore City 311 extract contains 19,359 requests. Cleaning retained 16,401. Point-in-polygon matching yielded 16,032 requests in 199 Baltimore City census tracts: 7,531 potholes, 8,191 BGE streetlights and 310 City streetlights. The reconstruction used the 2025 Maryland TIGER/Line tract boundaries and the team's 2020–2024 ACS five-year tract estimates. ACS values are retrospective context because that vintage became public in January 2026. [Baltimore 311 source layer](https://services1.arcgis.com/UWYHeuuJISiGmgXx/ArcGIS/rest/services/311_Customer_Service_Requests_2025/FeatureServer/0) · [Census ACS release updates](https://www.census.gov/programs-surveys/acs/news/updates/2026.html)

The public repository includes city request numbers, census tract IDs and predictions for individual requests. The slides show group summaries. A request number can be matched to the city's public 311 record, which may list a street address or coordinates. [City data fields](https://services1.arcgis.com/UWYHeuuJISiGmgXx/ArcGIS/rest/services/311_Customer_Service_Requests_2025/FeatureServer/0)

`data/snapshot.zip` contains four tables covering the raw extract, cleaned requests, requests matched to tracts, and tract summaries. Street addresses are omitted. Latitude and longitude are stored only as indicators of whether coordinates were recorded. The same convention applies to neighborhood, ZIP code, outcome text and the date strings in the cleaned and matched tables. The raw table keeps the timestamps needed to recalculate time to closure and overdue status. The analysis starts from the saved tract assignments. Rebuilding those assignments from coordinates requires the original request and boundary files.

To regenerate only the reduced bundle from that independently supplied archive:

```sh
python build_snapshot.py "/path/to/Baltimore_311_reference_experiments.zip" --output rebuilt/snapshot.zip
```

The source archive has SHA-256 `632f5bf5183530909f02056fbb66caac72e05d7c926fd312659d9e11fc0894de`. The runner checks model inputs column-by-column against the reduced matched table before fitting. The separate historical utility `models/prepare_data.py` documents the original point-in-polygon reconstruction from five source ZIPs and requires GeoPandas. It is outside the default analysis path.

## Main findings and reproducibility

We split the requests at random within 2025 (seed 42), with 12,825 for training and 3,207 for testing. We chose the pooled forest using five-fold cross-validation on the training set and the one-standard-error rule. We had already examined the test set, so we use it to describe errors. The pooled forest had a test MAE of 11.22 days and a test R² of 0.142 on log(1 + days). Predicting the median wait for each service had the lowest test MAE, 11.07 days. A forecast for future filings would need a later test period and training outcomes known by the forecast date.

| Metric | Submitted team output | Windows refit with pinned model libraries |
|---|---:|---:|
| Pooled RF mean CV log RMSE | 1.084074 | 1.084053 |
| Type-specific RF mean CV log RMSE | 1.083241 | 1.083311 |
| Pooled RF overall test MAE, days | 11.217809 | 11.218561 |
| Selected reference model | Pooled RF | Pooled RF |

The forest comparison recorded Python 3.13.18, NumPy 2.3.5, pandas 2.2.3 and scikit-learn 1.8.0. The independent Windows refit used Python 3.12.10, the same three model libraries, SciPy 1.16.3 and Matplotlib 3.11.0. The requirements retain the team's Matplotlib 3.10.8. The largest absolute change among the 3,207 pooled test predictions was about 0.34 days. A second check using scikit-learn 1.9.1 gave pooled/split CV log RMSE of 1.083954/1.083279, again selecting the pooled forest. Use the saved predictions to reproduce the precise figures quoted in the presentation.

Of the 1,650 BGE test requests, 236 stayed open more than 30 days. Those requests averaged 121.46 days to closure. The model predicted an average of 4.10 days for them. Across three demographic groups of census tracts (118, 70 and 11 tracts), BGE test MAE was 20.45, 19.95 and 24.75 days, respectively. The last estimate covers just 89 requests. The records describe how errors varied across groups but cannot establish why a given case took longer or whether an individual resident received unfair treatment.
