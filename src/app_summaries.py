"""Small summary tables for the app, recomputed from saved data.

Why: the EDA numbers were only printed in notebooks 02 and 05. The app must not
read raw data, so this script (run locally, once) writes small CSVs into
app/data/. Features are the v1 features and only TRAINING rows are summarised,
as in notebook 05. Run from the repo root:  python -m src.app_summaries
"""

import shutil

import numpy as np
import pandas as pd

from src.data_download import PROJECT_ROOT, RAW_DIR
from src.features import FEATURES, build_features
from src.labels import ALL_QUARTERS
from src.multi_quarter import load_all_quarters, quarter_counts

OUT = PROJECT_ROOT / "app" / "data"
# Saved test results of every method (D5.8). Copied, never recomputed.
TEST_FILES = ["test_metrics_all_models.csv", "test_intervals_all_models.csv"]


def copy_test_comparison() -> None:
    """Byte-for-byte copies, so the app shows exactly what was saved in reports/."""
    OUT.mkdir(exist_ok=True)
    for name in TEST_FILES:
        shutil.copyfile(PROJECT_ROOT / "reports" / name, OUT / name)


def main() -> None:
    copy_test_comparison()
    panel = load_all_quarters([RAW_DIR / q for q in ALL_QUARTERS])
    labelled = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "labelled.csv")

    # Labelled rows and positive rate per starting quarter (all splits).
    by_quarter = labelled.groupby(["quarter", "split"], sort=True).agg(
        rows=("label", "size"), positives=("label", "sum"),
        via_delinquency=("label_delinquency", "mean"), via_net_worth=("label_net_worth", "mean")).reset_index()
    by_quarter["positive_rate_pct"] = 100 * by_quarter["positives"] / by_quarter["rows"]
    by_quarter["via_delinquency_pct"] = 100 * by_quarter.pop("via_delinquency")
    by_quarter["via_net_worth_pct"] = 100 * by_quarter.pop("via_net_worth")
    by_quarter.to_csv(OUT / "quarter_summary.csv", index=False)

    # Credit unions per quarter (all sizes), and how many leave or arrive.
    counts = quarter_counts(panel)
    counts["no_filing_next_quarter"] = counts["left"].shift(-1)
    counts.reset_index().rename(columns={"arrived": "arrived_since_previous"}).drop(
        columns=["left"]).to_csv(OUT / "credit_unions_per_quarter.csv", index=False)

    # Training rows with their features (features at t use only quarters up to t).
    train = labelled[labelled["split"] == "train"][["cu_number", "quarter", "total_assets", "previous_label",
                                                    "label", "label_delinquency", "label_net_worth"]]
    train = train.merge(build_features(panel), on=["cu_number", "quarter"], how="left", validate="one_to_one")

    stats = train[FEATURES].describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.99]).T
    stats["missing"] = train[FEATURES].isna().sum()
    stats["variance"] = train[FEATURES].var()
    stats["skew"] = train[FEATURES].skew()
    stats.rename_axis("feature").reset_index().to_csv(OUT / "eda_feature_summary.csv", index=False)

    # Spearman (rank) correlation, because the features have long tails.
    train[FEATURES + ["label"]].corr(method="spearman").rename_axis("feature").reset_index().to_csv(
        OUT / "eda_correlation.csv", index=False)

    # Positive rate in each tenth of each feature.
    lines = []
    for feature in FEATURES:
        known = train[[feature, "label"]].dropna()
        tenth = pd.qcut(known[feature], 10, labels=False, duplicates="drop") + 1
        for number, rate in (100 * known.groupby(tenth)["label"].mean()).items():
            lines.append({"feature": feature, "tenth": int(number), "positive_rate_pct": rate})
    pd.DataFrame(lines).to_csv(OUT / "eda_decile_rates.csv", index=False)

    # Positive rate by size at t.
    names = ["$10-50M", "$50-100M", "$100-500M", ">=$500M"]
    band = pd.cut(train["total_assets"], [10e6, 50e6, 100e6, 500e6, np.inf], labels=names, right=False)
    sizes = train.groupby(band, observed=True).agg(
        rows=("label", "size"), positive_rate_pct=("label", "mean"),
        delinquency_signal_pct=("label_delinquency", "mean"), net_worth_signal_pct=("label_net_worth", "mean"))
    sizes[["positive_rate_pct", "delinquency_signal_pct", "net_worth_signal_pct"]] *= 100
    sizes.rename_axis("size_band").reset_index().to_csv(OUT / "eda_size_rates.csv", index=False)
    print("Wrote 6 summary files and 2 copied test files to app/data/ from", len(train), "training rows")


if __name__ == "__main__":
    main()
