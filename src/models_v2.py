"""Step 4: fit v2a and v2b, compare with the frozen v1, walk-forward, apply the rule.

Rules are D6.3 and D6.4 in docs/decision_log.md. Nothing here saves a model or
writes to models/ or reports/. No test row is ever loaded: only filings up to
2025-09 are read (the last validation label needs them), and every fit and
scoring step asserts that its largest starting quarter is below 2025-09.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from src.data_download import RAW_DIR, quarter_range
from src.features_v2 import FEATURES_V2A, FEATURES_V2B, build_features_v2b
from src.final_model import allocate_alerts, load_frozen, score_rows, scoreable_rows, training_band_rates
from src.labels import MIN_ASSETS
from src.labels_v2 import final_table_v2
from src.models import SEED, cluster_bootstrap, flag_metrics, forward_chaining_folds
from src.multi_quarter import load_all_quarters
from src.panel_v2 import round_net_worth_ratio
from src.prepare import CATEGORICAL, _encoder

TEST_START = "2025-09"  # the first test starting quarter: never used here
# The last validation label (starting 2025-06) needs the 2025-09 filing, so
# filings are read up to 2025-09. No row STARTING in 2025-09 can be built.
DEVELOPMENT_FILINGS = quarter_range("2020-03", "2025-09")
KEYS = ["cu_number", "quarter"]

# D6.4 (2): 8 settings; the rest as in D5.4.
GRID = {
    "model__learning_rate": [0.03, 0.1],
    "model__max_leaf_nodes": [7, 15],
    "model__min_samples_leaf": [200, 500],
}

LOG: list[dict] = []


def assert_no_test(frame: pd.DataFrame, step: str) -> str:
    """Stop if any row starts in the test period, and record the largest quarter."""
    largest = str(frame["quarter"].max())
    LOG.append({"step": step, "rows": len(frame), "largest starting quarter": largest})
    assert largest < TEST_START, f"{step}: starting quarter {largest} is in the test period"
    return largest


def load_development_v2():
    """Panel (filings to 2025-09), features, and the labelled table (train and validation)."""
    panel = round_net_worth_ratio(load_all_quarters([RAW_DIR / q for q in DEVELOPMENT_FILINGS]))
    features = build_features_v2b(panel)
    table = final_table_v2(panel)
    data = table[[*KEYS, "split", "total_assets", *CATEGORICAL, "previous_label", "label"]].merge(
        features, on=KEYS, how="left", validate="one_to_one")
    assert set(data["split"]) == {"train", "validation"}, "unexpected split in the development table"
    assert_no_test(data, "development table")
    return panel, features, data.sort_values(KEYS).reset_index(drop=True)


def scoreable_v2(panel, features, data, quarters: list[str]) -> pd.DataFrame:
    """Every credit union that can be scored at t, with v2b features (D5.5).

    Includes those with no filing at t+1: their label is NaN, but they take part
    in the alert allocation, as the count at t does not depend on the future.
    """
    at_t = panel[panel["quarter"].isin(quarters) & (panel["total_assets"] >= MIN_ASSETS)
                 & (panel["total_loans"] > 0)][[*KEYS, "total_assets", *CATEGORICAL]]
    rows = at_t.merge(features, on=KEYS, how="left", validate="one_to_one")
    rows = rows.merge(data[[*KEYS, "label", "previous_label"]], on=KEYS, how="left", validate="one_to_one")
    return rows.sort_values(KEYS).reset_index(drop=True)


def evaluable(rows: pd.DataFrame) -> pd.DataFrame:
    """Rows with an observed label and a previous label (D5.2)."""
    kept = rows[rows["label"].notna() & rows["previous_label"].notna()]
    return kept.astype({"label": int}).reset_index(drop=True)


def make_pipeline(numeric: list[str]) -> Pipeline:
    """The v1 tree pipeline for a given list of numeric features (D6.4 (4))."""
    prepare = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), numeric),
        ("categorical", _encoder(), CATEGORICAL),
    ])
    # early_stopping=False: its default holds out RANDOM rows, mixing quarters.
    model = HistGradientBoostingClassifier(
        max_iter=300, l2_regularization=1.0, early_stopping=False, random_state=SEED)
    return Pipeline([("prepare", prepare), ("model", model)])


def tune(numeric: list[str], train: pd.DataFrame, name: str):
    """Grid search on forward-chaining folds; returns the table and the chosen settings."""
    assert_no_test(train, f"tuning {name}")
    folds = forward_chaining_folds(train["quarter"].reset_index(drop=True))
    search = GridSearchCV(
        make_pipeline(numeric), GRID, cv=folds, scoring="average_precision",
        n_jobs=-1, refit=False, error_score="raise")
    search.fit(train[numeric + CATEGORICAL], train["label"])
    result = pd.DataFrame(search.cv_results_)
    table = pd.DataFrame({
        "learning_rate": result["param_model__learning_rate"],
        "max_leaf_nodes": result["param_model__max_leaf_nodes"],
        "min_samples_leaf": result["param_model__min_samples_leaf"],
        "cv_mean_ap": result["mean_test_score"],
        "cv_std_ap": result["std_test_score"],
    })
    # np.argmax returns the first maximum, which is the tie rule in D6.4 (2).
    best = int(np.argmax(table["cv_mean_ap"].to_numpy()))
    chosen = {k: search.cv_results_["params"][best][k] for k in GRID}
    return table, chosen, len(folds)


def fit_candidate(numeric: list[str], params: dict, rows: pd.DataFrame, step: str) -> Pipeline:
    assert_no_test(rows, step)
    return make_pipeline(numeric).set_params(**params).fit(rows[numeric + CATEGORICAL], rows["label"])


def predict(pipeline: Pipeline, numeric: list[str], frame: pd.DataFrame, step: str) -> np.ndarray:
    assert_no_test(frame, step)
    return pipeline.predict_proba(frame[numeric + CATEGORICAL])[:, 1]


def frozen_v1_scores(panel: pd.DataFrame, quarters: list[str]):
    """The frozen v1, loaded read-only, scored with its own v1 features and rates."""
    pipeline, rule = load_frozen()
    rows = scoreable_rows(panel, quarters)          # v1 features, v1 definition of the rows
    assert_no_test(rows, "frozen v1 scoring")
    return score_rows(rows, pipeline, rule["band_rates"]), rule


def alerts(rows: pd.DataFrame, probability, rates: dict, multiplier: float) -> np.ndarray:
    """D5.5 / D5.6 quotas within quarter and size band."""
    return allocate_alerts(rows, probability, rates, multiplier)


def average_precision_by_quarter(rows: pd.DataFrame, score) -> float:
    return float(average_precision_score(rows["label"], score))


def bootstrap_differences(rows: pd.DataFrame, probability: dict, repeats: int = 1000) -> pd.DataFrame:
    """Paired cluster bootstrap of average precision differences (D6.4 (9))."""
    actual = rows["label"].to_numpy()

    def ap(name, weight):
        return average_precision_score(actual, probability[name], sample_weight=weight)

    lines = []
    for first, second in [("v2a", "v1"), ("v2b", "v1"), ("v2b", "v2a")]:
        def statistic(weight, first=first, second=second):
            return ap(first, weight) - ap(second, weight)
        draws = cluster_bootstrap(rows, statistic, repeats)   # same resamples every time
        low, high = np.percentile(draws, [2.5, 97.5])
        lines.append({"difference": f"{first} minus {second}",
                      "estimate": statistic(np.ones(len(rows))), "low_95": low, "high_95": high})
    return pd.DataFrame(lines).set_index("difference")


def walk_forward(panel, features, data, quarters: list[str], chosen: dict) -> pd.DataFrame:
    """Refit on every labelled row before t, score t (D6.3 iii, D6.4 (6)).

    Returns one row per quarter with average precision and precision at k=1 for
    v2a, v2b and persistence, all on the same rows of that quarter.
    """
    numeric = {"v2a": FEATURES_V2A, "v2b": FEATURES_V2B}
    lines = []
    for t in quarters:
        fit_rows = data[data["quarter"] < t]
        frame = scoreable_v2(panel, features, data, [t])
        scored = {}
        for name, columns in numeric.items():
            model = fit_candidate(columns, chosen[name], fit_rows, f"walk-forward {name}, fit before {t}")
            scored[name] = predict(model, columns, frame, f"walk-forward {name}, score {t}")
        rates = training_band_rates(fit_rows)
        known = frame["label"].notna() & frame["previous_label"].notna()
        rows = frame[known].astype({"label": int}).reset_index(drop=True)
        line = {"quarter": t, "rows": len(rows), "positives": int(rows["label"].sum())}
        for name, probability in scored.items():
            flags = alerts(frame, probability, rates, 1.0)[known.to_numpy()]
            line[f"AP {name}"] = average_precision_score(rows["label"], probability[known.to_numpy()])
            line[f"precision k=1 {name}"] = flag_metrics(rows["label"], flags)["precision_%"]
        previous = rows["previous_label"].to_numpy()
        line["AP persistence"] = average_precision_score(rows["label"], previous)
        line["precision persistence"] = flag_metrics(rows["label"], previous == 1)["precision_%"]
        lines.append(line)
    return pd.DataFrame(lines).set_index("quarter")


def apply_rule(ap: dict, low95: dict, wins: dict) -> dict:
    """D6.3 (6), mechanically. ap, low95 and wins are keyed by v1, v2a, v2b."""
    chosen = "v2b" if ap["v2b"] - ap["v2a"] >= 0.005 else "v2a"
    gain = ap[chosen] - ap["v1"]
    steps = {
        "selected candidate": chosen,
        "v2b minus v2a": ap["v2b"] - ap["v2a"],
        "(i) selected minus v1 >= 0.02": (gain >= 0.02, gain),
        "(ii) lower 95% end of that difference > 0": (low95[chosen] > 0, low95[chosen]),
        "(iii) beats persistence in >= 10 of 13 quarters": (wins[chosen] >= 10, wins[chosen]),
    }
    adopted = all(steps[key][0] for key in list(steps)[2:])
    return {"steps": steps, "chosen": chosen, "adopted": adopted,
            "verdict": "v2 adopted" if adopted else "v1 stays"}
