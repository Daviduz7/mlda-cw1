"""The frozen model, the alert rule and the evaluation table (D5.4 to D5.6).

Fit on training rows and save (never touches test):
    python -m src.final_model
"""

import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

from src.data_download import PROJECT_ROOT
from src.features import build_features
from src.labels import FINAL_RULE, MIN_ASSETS, SPLITS, final_table
from src.models import SEED, SIZE_BANDS, SIZE_NAMES, cluster_bootstrap, search_spaces
from src.prepare import MODEL_COLUMNS, load_development
from src.target import build_transitions, label

MODEL_PATH = PROJECT_ROOT / "models" / "final_model.joblib"
RULE_PATH = PROJECT_ROOT / "models" / "final_rule.json"

# Chosen by forward-chaining CV on training rows (notebook 07), then frozen.
FROZEN_PARAMS = {
    "model__learning_rate": 0.03,
    "model__max_iter": 300,
    "model__max_leaf_nodes": 7,
    "model__min_samples_leaf": 200,
    "model__l2_regularization": 1.0,
}
OPERATING_POINTS = {"base rate": 1.0, "2x base rate": 2.0}


def fit_frozen(train: pd.DataFrame):
    pipeline = search_spaces()["hist gradient boosting"][0].set_params(**FROZEN_PARAMS)
    return pipeline.fit(train[MODEL_COLUMNS], train["label"])


def size_band(total_assets: pd.Series) -> pd.Series:
    return pd.cut(total_assets, SIZE_BANDS, labels=SIZE_NAMES, right=False).astype(str)


def training_band_rates(train: pd.DataFrame) -> dict:
    rates = train.groupby(size_band(train["total_assets"]))["label"].mean()
    return {name: float(rates[name]) for name in SIZE_NAMES}


def allocate_alerts(rows: pd.DataFrame, probability, rates: dict, multiplier: float):
    """Flag the top rows of each quarter and size band, up to the band's quota.

    Uses no labels: only probabilities, assets at t, how many rows are being
    scored, and the rates learned in training.
    """
    frame = pd.DataFrame(
        {"quarter": rows["quarter"].to_numpy(), "cu_number": rows["cu_number"].to_numpy(),
         "band": size_band(rows["total_assets"]).to_numpy(),
         # A plain array: a Series would bring its own index, and flags are
         # written by position.
         "score": np.asarray(probability)}
    )
    flags = np.zeros(len(frame), dtype=bool)
    for (_, band), group in frame.groupby(["quarter", "band"]):
        quota = int(np.rint(multiplier * rates[band] * len(group)))
        # cu_number breaks ties so the same input always gives the same alerts.
        top = group.sort_values(["score", "cu_number"], ascending=[False, True]).head(quota)
        flags[top.index] = True
    return flags


def measures(actual, score, flags) -> dict:
    """The brief's measures, plus PR-AUC (average precision) and the counts."""
    tn, fp, fn, tp = confusion_matrix(actual, flags, labels=[0, 1]).ravel()
    recall = tp / (tp + fn)
    return {
        "TPR": recall, "TNR": tn / (tn + fp),
        "AUC": roc_auc_score(actual, score),
        "Recall": recall,
        "Precision": tp / (tp + fp) if tp + fp else np.nan,
        "PR-AUC": average_precision_score(actual, score),
        "rows": len(actual), "positives": int(tp + fn), "alerts": int(tp + fp),
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
    }


def scoreable_rows(panel: pd.DataFrame, quarters: list[str]) -> pd.DataFrame:
    """Every credit union that can be scored at t, whatever happens afterwards.

    `previous_label` (t-1 to t) is known at t. `label` (t to t+1) is filled in
    only where the outcome can be observed in the panel given; otherwise NaN.
    """
    keep = ["cu_number", "quarter", "cu_name", "state", "cu_type", "limited_inc",
            "total_assets"]
    at_t = panel[panel["quarter"].isin(quarters) & (panel["total_assets"] >= MIN_ASSETS)
                 & (panel["total_loans"] > 0)]
    rows = at_t[keep].merge(build_features(panel), on=["cu_number", "quarter"],
                            how="left", validate="one_to_one")

    changes = build_transitions(panel)
    ended = changes.assign(previous_label=label(changes, FINAL_RULE)["either"])
    ended = ended[["cu_number", "next_quarter", "previous_label"]].rename(
        columns={"next_quarter": "quarter"})
    rows = rows.merge(ended, on=["cu_number", "quarter"], how="left", validate="one_to_one")

    outcomes = final_table(panel)[["cu_number", "quarter", "label"]]
    rows = rows.merge(outcomes, on=["cu_number", "quarter"], how="left",
                      validate="one_to_one")
    return rows.sort_values(["quarter", "cu_number"]).reset_index(drop=True)


def evaluable(scored: pd.DataFrame) -> pd.DataFrame:
    """Rows with an observed outcome and a persistence forecast."""
    rows = scored[scored["label"].notna() & scored["previous_label"].notna()]
    return rows.astype({"label": int}).reset_index(drop=True)


def score_rows(rows: pd.DataFrame, pipeline, rates: dict) -> pd.DataFrame:
    """Add the probability and the alert flag at each operating point."""
    out = rows.reset_index(drop=True).copy()
    out["probability"] = pipeline.predict_proba(out[MODEL_COLUMNS])[:, 1]
    for name, multiplier in OPERATING_POINTS.items():
        out[f"alert {name}"] = allocate_alerts(out, out["probability"], rates, multiplier)
    return out


def _forecasters(rows: pd.DataFrame) -> dict:
    """name -> (ranking score, yes/no flags)."""
    model = {
        f"boosting, {name}": (rows["probability"].to_numpy(),
                              rows[f"alert {name}"].to_numpy())
        for name in OPERATING_POINTS
    }
    # Persistence is yes/no, so its AUC and PR-AUC come from a 0/1 score.
    previous = rows["previous_label"].to_numpy()
    return {**model, "persistence": (previous, previous == 1)}


def comparison_table(scored: pd.DataFrame) -> pd.DataFrame:
    """Pooled and by size band, every forecaster on the same rows.

    Alerts are allocated over all scored rows first. Rows without an observed
    outcome or a previous label are then left out for every forecaster.
    """
    rows = evaluable(scored)
    bands = size_band(rows["total_assets"])
    lines = []
    for band in ["All", *SIZE_NAMES]:
        inside = np.ones(len(rows), bool) if band == "All" else (bands == band).to_numpy()
        actual = rows["label"].to_numpy()[inside]
        for name, (score, flags) in _forecasters(rows).items():
            lines.append({"band": band, "forecaster": name,
                          **measures(actual, score[inside], flags[inside])})
    return pd.DataFrame(lines)


def difference_intervals(scored: pd.DataFrame, repeats: int = 1000) -> pd.DataFrame:
    """Model minus persistence with 95% intervals, resampling credit unions."""
    rows = evaluable(scored)
    bands = size_band(rows["total_assets"])
    actual = rows["label"].to_numpy()
    forecasters = _forecasters(rows)
    base_score, base_flags = forecasters.pop("persistence")

    def precision(flags, w):
        return (w * flags * actual).sum() / (w * flags).sum()

    def recall(flags, w):
        return (w * flags * actual).sum() / (w * actual).sum()

    lines = []
    for band in ["All", *SIZE_NAMES]:
        inside = np.ones(len(rows), bool) if band == "All" else (bands == band).to_numpy()
        comparisons = []
        for name, (_, flags) in forecasters.items():
            for metric, function in [("Precision", precision), ("Recall", recall)]:
                comparisons.append((name, metric, lambda w, f=flags, g=function:
                                    g(f, w * inside) - g(base_flags, w * inside)))
        score = next(iter(forecasters.values()))[0]
        for metric, function in [("AUC", roc_auc_score), ("PR-AUC", average_precision_score)]:
            comparisons.append(("boosting (either point)", metric, lambda w, g=function:
                                g(actual[inside], score[inside], sample_weight=w[inside])
                                - g(actual[inside], base_score[inside], sample_weight=w[inside])))
        for name, metric, statistic in comparisons:
            draws = cluster_bootstrap(rows, statistic, repeats)
            low, high = np.percentile(draws, [2.5, 97.5])
            lines.append({"band": band, "forecaster": name, "measure": metric,
                          "minus_persistence": statistic(np.ones(len(rows))),
                          "low_95": low, "high_95": high})
    return pd.DataFrame(lines)


def file_hash(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_frozen():
    """Load the saved pipeline and rule, refusing a changed model file."""
    rule = json.loads(RULE_PATH.read_text())
    if file_hash(MODEL_PATH) != rule["model_sha256"]:
        raise RuntimeError("The model file does not match the frozen rule file")
    # joblib files can run code when loaded: only ever load our own.
    return joblib.load(MODEL_PATH), rule


def freeze() -> None:
    data = load_development()
    train = data[data["split"] == "train"]
    pipeline = fit_frozen(train)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH, compress=3)
    rule = {
        "decisions": "D5.4-D5.6",
        "training_quarters": SPLITS["train"],
        "training_rows": int(len(train)),
        "features": MODEL_COLUMNS,
        "parameters": FROZEN_PARAMS,
        "seed": SEED,
        "band_edges_assets": [10_000_000, 50_000_000, 100_000_000, 500_000_000],
        "band_rates": training_band_rates(train),
        "operating_points": OPERATING_POINTS,
        "scikit_learn": sklearn.__version__,
        "model_sha256": file_hash(MODEL_PATH),
    }
    RULE_PATH.write_text(json.dumps(rule, indent=2) + "\n")
    print(json.dumps(rule, indent=2))


if __name__ == "__main__":
    freeze()
