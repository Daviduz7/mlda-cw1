"""The three models, forward-chaining tuning, and comparison with persistence."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer

from src.prepare import linear_preprocessor, tree_preprocessor

SEED = 42
SIZE_BANDS = [10e6, 50e6, 100e6, 500e6, np.inf]
SIZE_NAMES = ["$10-50M", "$50-100M", "$100-500M", ">=$500M"]


def forward_chaining_folds(quarters: pd.Series, first_validation: int = 3) -> list:
    """Train on all earlier quarters, validate on the next one.

    Returns (train positions, validation positions) pairs. No gap is needed:
    the label of the last fitting quarter uses the filing of the validation
    quarter, which is already known when those predictions are made.
    """
    ordered = sorted(quarters.unique())
    values = quarters.to_numpy()
    return [
        (np.flatnonzero(np.isin(values, ordered[:k])), np.flatnonzero(values == ordered[k]))
        for k in range(first_validation, len(ordered))
    ]


def search_spaces() -> dict:
    """Name -> (pipeline, parameter grid)."""
    logistic = Pipeline(
        [("prepare", linear_preprocessor()),
         ("model", LogisticRegression(max_iter=5000))]
    )
    forest = Pipeline(
        [("prepare", tree_preprocessor()),
         ("model", RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=1))]
    )
    # early_stopping=False: its default holds out a RANDOM part of the training
    # data on samples this large, which would mix earlier and later quarters.
    boosting = Pipeline(
        [("prepare", tree_preprocessor()),
         ("model", HistGradientBoostingClassifier(early_stopping=False, random_state=SEED))]
    )
    return {
        "logistic regression": (logistic, {
            "prepare__numeric__clip__tail": [0.001, 0.005, 0.025],
            # Splines let a linear model follow the U-shapes seen in the EDA.
            "prepare__numeric__shape": [
                "passthrough",
                SplineTransformer(n_knots=5, degree=3, knots="quantile", include_bias=False),
            ],
            "model__C": [0.001, 0.01, 0.1, 1.0, 10.0],
            "model__class_weight": [None, "balanced"],
        }),
        "random forest": (forest, {
            "model__max_depth": [6, 10, None],
            "model__min_samples_leaf": [10, 50, 200],
            "model__max_features": ["sqrt", 0.5],
            "model__class_weight": [None, "balanced_subsample"],
        }),
        "hist gradient boosting": (boosting, {
            "model__learning_rate": [0.01, 0.03, 0.1],
            "model__max_iter": [100, 300],
            "model__max_leaf_nodes": [7, 15, 31],
            "model__min_samples_leaf": [50, 200],
            "model__l2_regularization": [0.0, 1.0],
        }),
    }


def tune(name: str, X: pd.DataFrame, y: pd.Series, folds: list) -> GridSearchCV:
    """Grid search on forward-chaining folds, then refit on all training rows.

    Average precision (area under the precision-recall curve) is the target
    because only about one row in ten is positive.
    """
    pipeline, grid = search_spaces()[name]
    search = GridSearchCV(
        pipeline, grid, cv=folds, n_jobs=-1, refit="average_precision",
        scoring=["average_precision", "roc_auc"], return_train_score=True,
        error_score="raise",
    )
    return search.fit(X, y)


def out_of_fold(search: GridSearchCV, X: pd.DataFrame, y: pd.Series, folds: list):
    """Predictions for each fold from a model fitted on earlier quarters only."""
    actual, scores, positions = [], [], []
    for fit_rows, score_rows in folds:
        model = search.best_estimator_.__sklearn_clone__()
        model.fit(X.iloc[fit_rows], y.iloc[fit_rows])
        actual.append(y.iloc[score_rows].to_numpy())
        scores.append(model.predict_proba(X.iloc[score_rows])[:, 1])
        positions.append(score_rows)
    return np.concatenate(actual), np.concatenate(scores), np.concatenate(positions)


def best_f1_threshold(actual: np.ndarray, scores: np.ndarray) -> float:
    """Cut-off with the highest F1. Use on training out-of-fold scores only."""
    precision, recall, thresholds = precision_recall_curve(actual, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def matched_alerts(rows: pd.DataFrame, scores) -> np.ndarray:
    """In each quarter, flag as many top-scored rows as persistence flags.

    Equal alert numbers make precision and recall directly comparable with the
    yes/no persistence forecast. The number is known at quarter t.
    """
    frame = rows[["quarter", "cu_number", "previous_label"]].assign(score=np.asarray(scores))
    flags = pd.Series(False, index=frame.index)
    for _, group in frame.groupby("quarter"):
        count = int(group["previous_label"].sum())
        # cu_number breaks ties so that the result is the same on every run.
        top = group.sort_values(["score", "cu_number"], ascending=[False, True]).head(count)
        flags.loc[top.index] = True
    return flags.to_numpy()


def flag_metrics(actual, flags) -> dict:
    actual, flags = np.asarray(actual).astype(bool), np.asarray(flags).astype(bool)
    hits = (actual & flags).sum()
    precision = hits / flags.sum() if flags.sum() else np.nan
    recall = hits / actual.sum() if actual.sum() else np.nan
    total = flags.sum() + actual.sum()
    return {
        "alerts": int(flags.sum()),
        "hits": int(hits),
        "precision_%": 100 * precision,
        "recall_%": 100 * recall,
        "f1": 2 * hits / total if total else np.nan,
        "lift": precision / actual.mean() if actual.any() else np.nan,
    }


def compare(rows: pd.DataFrame, scores: dict, flags: dict) -> pd.DataFrame:
    """One line per forecaster, all on exactly the same rows."""
    out = {}
    for name, score in scores.items():
        out[name] = {
            "avg_precision": average_precision_score(rows["label"], score),
            "roc_auc": roc_auc_score(rows["label"], score),
            **flag_metrics(rows["label"], flags[name]),
        }
    return pd.DataFrame(out).T.astype({"alerts": int, "hits": int})


def cluster_bootstrap(rows: pd.DataFrame, statistic, repeats: int = 1000) -> np.ndarray:
    """Resample whole credit unions and recompute `statistic(weights)`.

    One credit union appears in several rows that are not independent, so
    resampling single rows would make the uncertainty look too small.
    """
    generator = np.random.default_rng(SEED)
    _, group = np.unique(rows["cu_number"].to_numpy(), return_inverse=True)
    n_groups = group.max() + 1
    results = []
    for _ in range(repeats):
        drawn = np.bincount(generator.integers(0, n_groups, n_groups), minlength=n_groups)
        results.append(statistic(drawn[group]))
    return np.array(results)
