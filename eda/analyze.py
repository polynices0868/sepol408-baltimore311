"""Rebuild the member 1 aggregate tables and figures from the local project snapshot."""
from pathlib import Path

import numpy as np
import pandas as pd

from figures import draw_figures


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "data" / "snapshot.zip"
TABLES = HERE / "tables"
GROUPS = {
    "TRM-Potholes": "pothole",
    "BGE-StLight(s) Out": "streetlight_bge",
    "TRM-Street Light Out": "streetlight_city",
}
REASONS = ["deleted", "duplicate_status", "open_or_no_close", "transferred",
           "negative_wait", "missing_coordinates", "unmatched_tract"]


def read_inputs():
    from zipfile import ZipFile
    with ZipFile(SOURCE) as archive:
        raw = pd.read_csv(archive.open("raw.csv"), dtype={"ServiceRequestNum": str}).set_index("ServiceRequestNum", verify_integrity=True)
        clean = pd.read_csv(archive.open("clean.csv"), dtype={"sr_number": str}).set_index("sr_number", verify_integrity=True)
        matched = pd.read_csv(archive.open("matched.csv"), dtype={"sr_number": str, "GEOID": str}).set_index("sr_number", verify_integrity=True)
        tracts = pd.read_csv(archive.open("tracts.csv"), dtype={"GEOID": str}).set_index("GEOID", verify_integrity=True)
    assert all(frame.index.notna().all() for frame in (raw, clean, matched, tracts))
    return raw, clean, matched, tracts


def audit_rows(raw, clean, matched, tracts):
    created = pd.to_datetime(raw.CreatedDate, unit="ms")
    closed = pd.to_datetime(raw.CloseDate, unit="ms")
    status = raw.SRStatus
    group = raw.SRType.map(GROUPS)
    assert group.notna().all() and created.dt.year.eq(2025).all()
    ledger = pd.DataFrame({"request_group": group, "month": created.dt.month,
                           "day": created.dt.date, "disposition": "matched"})
    # The first applicable reason wins, matching the team's cleaning order.
    masks = [
        raw.IsDeleted.eq(1), status.str.replace(" ", "").str.contains("Duplicate", case=False),
        status.str.startswith("Open") | closed.isna(), status.eq("Closed (Transferred)"),
        closed.lt(created), raw[["Latitude", "Longitude"]].isna().any(axis=1),
    ]
    for reason, mask in zip(REASONS[:-1], masks):
        ledger.loc[mask & ledger.disposition.eq("matched"), "disposition"] = reason
    retained = ledger.index[ledger.disposition.eq("matched")]
    assert set(retained) == set(clean.index) and matched.index.isin(clean.index).all()
    ledger.loc[retained.difference(matched.index), "disposition"] = "unmatched_tract"
    elapsed = (closed - created).dt.total_seconds().div(86400)
    np.testing.assert_allclose(clean.wait_days, elapsed.loc[clean.index], atol=0.00000051, rtol=0)
    assert np.array_equal(clean.overdue, closed.gt(pd.to_datetime(raw.DueDate, unit="ms")).loc[clean.index])
    assert np.array_equal(clean.created_month, ledger.month.loc[clean.index])
    assert np.array_equal(clean.request_group, group.loc[clean.index])
    pd.testing.assert_frame_equal(matched[clean.columns], clean.loc[matched.index], check_dtype=False)
    assert matched.GEOID.notna().all() and set(matched.GEOID) == set(tracts.index)
    by_tract = matched.groupby(["GEOID", "request_group"]).size().unstack(fill_value=0)
    for category in GROUPS.values():
        assert np.array_equal(by_tract.loc[tracts.index, category], tracts[category + "_count"])
    np.testing.assert_allclose(matched.groupby("GEOID").wait_days.mean().loc[tracts.index],
                               tracts.mean_wait_days, atol=1e-8)
    return ledger


def counts(ledger, keys, index):
    counts = (ledger.groupby(keys + ["disposition"]).size().unstack(fill_value=0)
              .reindex(index=index, columns=REASONS + ["matched"], fill_value=0))
    counts.insert(0, "raw", counts.sum(axis=1))
    counts.insert(1, "clean", counts.matched + counts.unmatched_tract)
    return counts


def wait_stats(frame):
    w = frame.wait_days
    return {"n": len(frame), "mean_days": w.mean(), "median_days": w.median(),
            "p90_days": w.quantile(.9), "max_days": w.max(),
            "overdue_pct": 100 * frame.overdue.mean(),
            **{f"over_{d}d_pct": 100 * w.gt(d).mean() for d in (7, 30, 90)}}


def write_table(name, table, index=False):
    table.to_csv(TABLES / (name + ".csv"), index=index, float_format="%.6f")


def open_case_sensitivity(raw, ledger):
    # Before coordinate exclusions, preserve closed and unresolved non-transfer cases.
    keep = ledger.disposition.isin(["matched", "unmatched_tract", "missing_coordinates", "open_or_no_close"])
    sample = ledger.loc[keep]
    rows = []
    for group, part in sample.groupby("request_group"):
        closed_ids = part.index[part.disposition.ne("open_or_no_close")]
        durations = (raw.loc[closed_ids, "CloseDate"] - raw.loc[closed_ids, "CreatedDate"]) / 86_400_000
        assert durations.notna().all() and durations.ge(0).all()
        unresolved = len(part) - len(durations)
        # Extremal ranks bound the cohort median for any nonnegative eventual waits.
        rows.append({"request_group": group, "eligible_before_geography": len(part),
                     "closed": len(durations), "open_or_no_close": unresolved,
                     "open_pct": 100 * unresolved / len(part),
                     "closed_median_days": durations.median(),
                     "median_lower_days": np.median(np.r_[durations, np.zeros(unresolved)]),
                     "median_upper_days": np.median(np.r_[durations, np.full(unresolved, np.inf)])})
    return pd.DataFrame(rows)


def main():
    raw, clean, matched, tracts = read_inputs()
    ledger = audit_rows(raw, clean, matched, tracts)
    TABLES.mkdir(exist_ok=True)
    types = pd.Index(GROUPS.values(), name="request_group")
    months = pd.Index(range(1, 13), name="month")
    grid = pd.MultiIndex.from_product([months, types])
    by_type = counts(ledger, ["request_group"], types)
    by_month = counts(ledger, ["month"], months)
    by_month["raw_days_with_requests"] = ledger.groupby("month").day.nunique()
    by_month_type = counts(ledger, ["month", "request_group"], grid)
    write_table("selection_by_type", by_type, True)
    write_table("selection_by_month", by_month, True)
    write_table("selection_by_month_and_type", by_month_type, True)

    excluded = clean.loc[~clean.index.isin(matched.index)]
    rows = []
    for label, frame in [("clean", clean), ("unmatched", excluded), ("matched", matched)]:
        for category in ["all", *types]:
            subset = frame if category == "all" else frame.loc[frame.request_group.eq(category)]
            rows.append({"sample": label, "request_group": category, **wait_stats(subset)})
    waits = pd.DataFrame(rows)
    write_table("wait_by_sample_and_type", waits)
    missing = pd.DataFrame({"field": matched.columns, "missing_requests": matched.isna().sum().values})
    missing["total_requests"] = len(matched)
    write_table("matched_missingness", missing)
    write_table("open_case_sensitivity", open_case_sensitivity(raw, ledger))
    draw_figures(HERE / "figures", by_type, by_month, by_month_type, waits, len(tracts))
    print(f"Verified {len(raw):,} raw, {len(clean):,} clean, {len(matched):,} matched, "
          f"{len(tracts)} tracts. Updated six tables and four figures.")


if __name__ == "__main__":
    main()
