"""Check the submitted numbers or rebuild the complete analysis in an isolated copy."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile

import pandas as pd

ROOT = Path(__file__).resolve().parent
COMPONENTS = ("data", "eda", "models", "type_comparison", "diagnostics")


def command(folder, script, *arguments):
    print(f"Running {folder.name}/{script}", flush=True)
    environment = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg",
                       OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    subprocess.run([sys.executable, str(folder / script), *map(str, arguments)],
                   cwd=folder, env=environment, check=True)


def compare_tables(filenames, actual, expected):
    for name in filenames:
        left, right = (pd.read_csv(folder / name) for folder in (actual, expected))
        pd.testing.assert_frame_equal(left, right, check_dtype=False, check_exact=False,
                                      rtol=1e-9, atol=1e-9, obj=name)
    print(f"Matched {len(filenames)} tables in {actual.parent.name}.", flush=True)


def evaluate(stage, refit):
    for component in COMPONENTS:
        shutil.copytree(ROOT / component, stage / component,
                        ignore=shutil.ignore_patterns("__pycache__", ".ipynb_checkpoints"))
    eda, models, split, diagnostics = (stage / name for name in COMPONENTS[1:])
    if refit:
        for component, subfolder in [(eda, "tables"), (eda, "figures"), (models, "results"),
                                     (models, "figures"), (split, "results"), (split, "figures"),
                                     (diagnostics, "tables"), (diagnostics, "figures")]:
            for path in (component / subfolder).iterdir():
                if path.is_file() and path.name != "data_audit.json":
                    path.unlink()
    with ZipFile(stage / "data/snapshot.zip") as source:
        unpacked = stage / "data"
        for filename in ("matched.csv", "tracts.csv"):
            with source.open(filename) as src, (unpacked / filename).open("wb") as dest:
                shutil.copyfileobj(src, dest)
    matched_path, tract_path = unpacked / "matched.csv", unpacked / "tracts.csv"
    model_inputs = pd.read_csv(models / "data/model_input.csv", dtype={"sr_number": str, "GEOID": str})
    snapshot = pd.read_csv(matched_path, dtype={"sr_number": str, "GEOID": str})
    pd.testing.assert_frame_equal(snapshot[model_inputs.columns], model_inputs,
                                  rtol=1e-10, atol=1e-10, check_exact=False)
    command(eda, "analyze.py")
    compare_tables(sorted(p.name for p in (ROOT / "eda/tables").glob("*.csv")),
                   eda / "tables", ROOT / "eda/tables")
    command(diagnostics, "community_bge_analysis.py", matched_path, tract_path)
    community = ("bge_by_month.csv", "bge_by_origin.csv", "bge_by_council_district.csv",
                 "bge_tract_spearman.csv", "wait_by_income_group.csv", "wait_by_black_group.csv")
    compare_tables(community, diagnostics / "tables", ROOT / "diagnostics/tables")
    command(diagnostics, "reuse_junzhe_clusters.py", tract_path, matched_path)
    cluster_tables = ("junzhe_tract_clusters.csv", "wait_by_junzhe_cluster.csv",
                      "request_mix_by_junzhe_cluster.csv")
    compare_tables(cluster_tables, diagnostics / "tables", ROOT / "diagnostics/tables")
    command(diagnostics, "fig_clusters.py")
    if refit:
        command(models, "run_models.py")
        command(models, "check_no_acs.py")
        command(models, "make_figures.py")
        command(split, "type_models.py")
        command(split, "make_figures.py")
        command(split, "slide_numbers.py")
    command(models, "verify_final.py")
    command(split, "verify_member3.py", models)
    if refit:
        command(diagnostics, "error_importance_final.py", models, split, tract_path)
    command(diagnostics, "disparity_by_tract_type.py", split, diagnostics / "tables/junzhe_tract_clusters.csv")
    disparity = ("disparity_error_by_tract_type.csv", "disparity_error_by_tract_type_and_request.csv")
    if not refit:
        compare_tables(disparity, diagnostics / "tables", ROOT / "diagnostics/tables")
    disparity_rows = pd.read_csv(diagnostics / "tables" / disparity[0])
    assert len(disparity_rows) == 3 and disparity_rows.test_requests.sum() == 3207
    command(diagnostics, "fig_disparity.py")
    command(diagnostics, "fig_disparity_compact.py")
    pooled = pd.read_csv(models / "results/test_metrics.csv").set_index(["model", "request_group"])
    cv = pd.read_csv(models / "results/cv_summary.csv").set_index("model")
    summary = {
        "mode": "refit" if refit else "verify",
        "selected": json.loads((models / "results/selection.json").read_text())["selected"],
        "pooled_cv_log_rmse": cv.loc["Pooled RF", "rmse_log_mean"],
        "type_specific_cv_log_rmse": cv.loc["Type-specific RF", "rmse_log_mean"],
        "pooled_test_mae_days": pooled.loc[("Pooled RF", "ALL"), "mae_days"],
        "type_median_test_mae_days": pooled.loc[("Type median", "ALL"), "mae_days"],
        "bge_test_mae_days": pooled.loc[("Pooled RF", "streetlight_bge"), "mae_days"],
    }
    print(json.dumps(summary, indent=2), flush=True)
    (stage / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("verify", "refit"))
    parser.add_argument("--out", type=Path, help="Save the run in a new or empty directory.")
    args = parser.parse_args()
    if args.out:
        dest = args.out.resolve()
        if any(dest == ROOT / name or (ROOT / name) in dest.parents for name in COMPONENTS):
            parser.error("Choose an output folder outside the source components.")
        dest.mkdir(parents=True, exist_ok=True)
        if any(dest.iterdir()):
            parser.error("Choose a new or empty output directory.")
        evaluate(dest, args.mode == "refit")
        print(f"Completed. Run files are in {dest}")
    else:
        with tempfile.TemporaryDirectory(prefix="baltimore311-") as tmp:
            evaluate(Path(tmp), args.mode == "refit")
        print("Completed. Supply --out to retain the run.")


if __name__ == "__main__":
    main()
