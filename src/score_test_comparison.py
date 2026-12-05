"""D5.8: logistic regression and random forest on the TEST split, for comparison only.

    python -m src.score_test_comparison

The final model stays histogram gradient boosting whatever this shows. Nothing is
tuned, no model is saved, and no existing result is touched: two NEW files are
written, and the script refuses to run again once they exist.

Boosting is NOT scored again: its per-row test scores and alerts were saved at
the one-time scoring (data/processed/app_scores.csv), and its results are copied
from reports/test_metrics.csv and test_intervals.csv.
"""

import ast
import json

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score

from src.app_data import read_app_data
from src.data_download import PROJECT_ROOT
from src.final_model import (RULE_PATH, comparison_table, difference_intervals, evaluable,
                             measures, score_rows, scoreable_rows, size_band)
from src.labels import SPLITS, load_panel
from src.models import SIZE_NAMES, cluster_bootstrap, search_spaces
from src.prepare import MODEL_COLUMNS, load_development

REPORTS = PROJECT_ROOT / "reports"
METRICS_OUT = REPORTS / "test_metrics_all_models.csv"
INTERVALS_OUT = REPORTS / "test_intervals_all_models.csv"
MODELS = ["logistic regression", "random forest"]
BANDS = ["All", *SIZE_NAMES]
ALERT_COLUMNS = {1: "alert base rate", 2: "alert 2x base rate"}


# ----- settings and fitting (training rows only) ------------------------------------

def best_cv_settings(name: str) -> dict:
    """The setting with the highest CV average precision recorded from notebook 07."""
    table = pd.read_csv(PROJECT_ROOT / "app" / "data" / "models_tuning.csv")
    rows = table[table["model"] == name]
    best = rows.loc[rows["cv_ap"].idxmax()]
    assert best["rank"] == 1, "the highest CV score should be the first-ranked row"
    return ast.literal_eval(best["chosen_setting"])


def pipeline_for(name: str, chosen: dict):
    """The src/models.py pipeline with the chosen setting, e.g. C -> model__C."""
    pipeline, grid = search_spaces()[name]
    parameters = {}
    for short, value in chosen.items():
        key = next(k for k in grid if k.split("__")[-1] == short)
        if short == "shape":  # recorded as the word "splines": use the grid's own transformer
            value = clone(next(option for option in grid[key] if option != "passthrough"))
        parameters[key] = value
    return pipeline.set_params(**parameters)


def fit_on_training() -> dict:
    data = load_development()  # train and validation only; it cannot contain test rows
    train = data[data["split"] == "train"]
    assert train["quarter"].max() < "2025-03", "training rows must end before validation"
    print(f"Training rows: {len(train):,}, starting quarters {train['quarter'].min()} to {train['quarter'].max()}")

    saved = pd.read_csv(PROJECT_ROOT / "app" / "data" / "models_validation.csv").set_index("forecaster")
    known = data[(data["split"] == "validation") & data["previous_label"].notna()]
    models = {}
    for name in MODELS:
        chosen = best_cv_settings(name)
        models[name] = pipeline_for(name, chosen).fit(train[MODEL_COLUMNS], train["label"])
        # Check BEFORE any test row is loaded: the same model must give the same
        # validation results as notebook 07, otherwise stop here.
        probability = models[name].predict_proba(known[MODEL_COLUMNS])[:, 1]
        ap = average_precision_score(known["label"], probability)
        auc = roc_auc_score(known["label"], probability)
        print(f"{name}: {chosen} | validation AP {ap:.3f} AUC {auc:.3f} "
              f"(notebook 07: {saved.loc[name, 'avg_precision']:.3f} / {saved.loc[name, 'roc_auc']:.3f})")
        if (round(ap, 3), round(auc, 3)) != (saved.loc[name, "avg_precision"], saved.loc[name, "roc_auc"]):
            raise SystemExit(f"{name} does not reproduce its validation result. Test rows were not loaded.")
    return models


# ----- result tables ------------------------------------------------------------------

def model_metrics(scored: pd.DataFrame, name: str) -> pd.DataFrame:
    """The same measures as the first test run, for one newly scored model."""
    rows = evaluable(scored)
    bands = size_band(rows["total_assets"])
    lines = []
    for k, column in ALERT_COLUMNS.items():
        for band in BANDS:
            inside = np.ones(len(rows), bool) if band == "All" else (bands == band).to_numpy()
            m = measures(rows["label"].to_numpy()[inside], rows["probability"].to_numpy()[inside],
                         rows[column].to_numpy()[inside])
            lines.append({"band": band, "k": k, "forecaster": name, "source": "scored for D5.8",
                          "TPR_recall": m["TPR"], "TNR": m["TNR"], "AUC": m["AUC"], "Precision": m["Precision"],
                          "PR_AUC": m["PR-AUC"], "rows": m["rows"], "positives": m["positives"],
                          "alerts": m["alerts"], "TP": m["TP"], "FP": m["FP"], "FN": m["FN"], "TN": m["TN"]})
    return pd.DataFrame(lines)


def copied_metrics(saved: pd.DataFrame) -> pd.DataFrame:
    """Boosting and persistence exactly as written by the one-time scoring."""
    wanted = [(1, "boosting, base rate", "boosting"), (2, "boosting, 2x base rate", "boosting"),
              (1, "persistence", "persistence"), (2, "persistence", "persistence")]
    parts = []
    for k, old_name, new_name in wanted:
        part = saved[saved["forecaster"] == old_name].rename(
            columns={"TPR": "TPR_recall", "PR-AUC": "PR_AUC"}).drop(columns="Recall")
        parts.append(part.assign(k=k, forecaster=new_name, source="copied from test_metrics.csv"))
    return pd.concat(parts)


def ordered(metrics: pd.DataFrame) -> pd.DataFrame:
    """Report order: k, then band (All first), then LR, forest, boosting, persistence."""
    position = {"band": BANDS, "forecaster": [*MODELS, "boosting", "persistence"]}
    columns = ["band", "k", "forecaster", "source", "TPR_recall", "TNR", "AUC", "Precision", "PR_AUC",
               "rows", "positives", "alerts", "TP", "FP", "FN", "TN"]
    return metrics[columns].sort_values(
        ["k", "band", "forecaster"],
        key=lambda s: s if s.name == "k" else s.map(position[s.name].index)).reset_index(drop=True)


def against_persistence(intervals: pd.DataFrame, name: str) -> pd.DataFrame:
    """Rename the columns of difference_intervals' output (also used for test_intervals.csv)."""
    k = intervals["forecaster"].map({"boosting, base rate": "1", "boosting, 2x base rate": "2",
                                     "boosting (either point)": "either"})
    return pd.DataFrame({"band": intervals["band"], "comparison": f"{name} minus persistence", "k": k,
                         "measure": intervals["measure"], "difference": intervals["minus_persistence"],
                         "low_95": intervals["low_95"], "high_95": intervals["high_95"]})


def against_boosting(scored: pd.DataFrame, boosting: pd.DataFrame, name: str, repeats: int = 1000) -> pd.DataFrame:
    """One model minus boosting on the same rows, credit unions resampled together."""
    rows, other = evaluable(scored), evaluable(boosting)
    assert (rows[["cu_number", "quarter"]].values == other[["cu_number", "quarter"]].values).all()
    bands = size_band(rows["total_assets"])
    actual = rows["label"].to_numpy()

    def precision(flags, w):
        return (w * flags * actual).sum() / (w * flags).sum()

    def recall(flags, w):
        return (w * flags * actual).sum() / (w * actual).sum()

    lines = []
    for band in BANDS:
        inside = np.ones(len(rows), bool) if band == "All" else (bands == band).to_numpy()
        comparisons = []
        for k, column in ALERT_COLUMNS.items():
            mine, theirs = rows[column].to_numpy(), other[column].to_numpy()
            for measure, f in [("Precision", precision), ("Recall", recall)]:
                comparisons.append((str(k), measure, lambda w, f=f, mine=mine, theirs=theirs:
                                    f(mine, w * inside) - f(theirs, w * inside)))
        for measure, f in [("AUC", roc_auc_score), ("PR-AUC", average_precision_score)]:
            comparisons.append(("either", measure, lambda w, f=f:
                                f(actual[inside], rows["probability"].to_numpy()[inside], sample_weight=w[inside])
                                - f(actual[inside], other["probability"].to_numpy()[inside], sample_weight=w[inside])))
        for k, measure, statistic in comparisons:
            low, high = np.percentile(cluster_bootstrap(rows, statistic, repeats), [2.5, 97.5])
            lines.append({"band": band, "comparison": f"{name} minus boosting", "k": k, "measure": measure,
                          "difference": statistic(np.ones(len(rows))), "low_95": low, "high_95": high})
    return pd.DataFrame(lines)


# ----- the one run ------------------------------------------------------------------

def main() -> None:
    if METRICS_OUT.exists() or INTERVALS_OUT.exists():
        raise SystemExit("The comparison was already run: its files exist in reports/. Not re-running.")
    models = fit_on_training()
    rates = json.loads(RULE_PATH.read_text())["band_rates"]  # training band rates of D5.5

    rows = scoreable_rows(load_panel(), SPLITS["test"])
    scored = {name: score_rows(rows, model, rates) for name, model in models.items()}

    # Boosting: the scores and alerts saved at the one-time scoring, row for row.
    app = read_app_data()
    app = app[app["quarter"].isin(SPLITS["test"])].reset_index(drop=True)
    for column in ["cu_number", "quarter"]:
        assert (app[column].values == rows[column].values).all(), f"rows differ in {column}"
    for column in ["label", "previous_label"]:
        assert np.array_equal(app[column].astype(float).values, rows[column].astype(float).values, equal_nan=True)
    boosting = rows.assign(**{"probability": app["probability"].values,
                              "alert base rate": app["alert_base"].values,
                              "alert 2x base rate": app["alert_2x"].values})

    # Sanity checks against the existing result files.
    known = evaluable(boosting)
    print(f"Evaluable test rows: {len(known):,} | positives: {int(known['label'].sum()):,}")
    assert (len(known), int(known["label"].sum())) == (10604, 1171)
    saved_metrics = pd.read_csv(REPORTS / "test_metrics.csv", float_precision="round_trip")
    saved_intervals = pd.read_csv(REPORTS / "test_intervals.csv", float_precision="round_trip")
    again = comparison_table(boosting)
    gap = max((again[c] - saved_metrics[c]).abs().max() for c in again.columns[2:])
    assert (again[["band", "forecaster"]].values == saved_metrics[["band", "forecaster"]].values).all()
    print(f"Boosting and persistence rebuilt from the saved rows vs test_metrics.csv: largest difference {gap:.2e}")
    assert gap < 1e-12
    redo = difference_intervals(boosting)
    gap = max((redo[c] - saved_intervals[c]).abs().max() for c in ["minus_persistence", "low_95", "high_95"])
    print(f"Same bootstrap code on the saved boosting rows vs test_intervals.csv: largest difference {gap:.2e}")
    assert gap < 1e-12

    metrics = ordered(pd.concat([*(model_metrics(scored[n], n) for n in MODELS), copied_metrics(saved_metrics)]))

    intervals = pd.concat(
        [against_persistence(difference_intervals(scored[n]), n) for n in MODELS]
        + [against_persistence(saved_intervals, "boosting")]  # copied, not recomputed
        + [against_boosting(scored[n], boosting, n) for n in MODELS]).reset_index(drop=True)

    # Written only after everything above succeeded.
    metrics.to_csv(METRICS_OUT, index=False)
    intervals.to_csv(INTERVALS_OUT, index=False)
    print(f"Wrote {METRICS_OUT.name} ({len(metrics)} rows) and {INTERVALS_OUT.name} ({len(intervals)} rows)")


if __name__ == "__main__":
    main()
