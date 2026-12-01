"""Candidate "deterioration" labels and the persistence baseline.

Nothing here is final: the rules are options to compare on the training period.
"""

import pandas as pd

from src.data_download import RAW_DIR, quarter_range
from src.multi_quarter import load_all_quarters

# A one-quarter change is training data only if BOTH of its quarters are inside
# this window, so no later filing influences any threshold.
TRAIN_FIRST, TRAIN_LAST = "2023-06", "2025-03"


def load_training_panel() -> pd.DataFrame:
    """Load the training quarters only; later files are never opened."""
    return load_all_quarters([RAW_DIR / q for q in quarter_range(TRAIN_FIRST, TRAIN_LAST)])


def add_ratios(panel: pd.DataFrame) -> pd.DataFrame:
    """Add the two ratios, both in percent."""
    loans = panel["total_loans"].where(panel["total_loans"] > 0)  # no loans -> NaN
    return panel.assign(
        delinq_rate=100 * panel["delinquent_loans_60d"] / loans,
        nw_ratio=panel["net_worth_ratio_bp"] / 100,
    )


def build_transitions(panel: pd.DataFrame) -> pd.DataFrame:
    """One row per credit union and pair of consecutive quarters (t, t+1).

    Rows are matched on the calendar quarter, not with shift(), so a gap in a
    credit union's history can never be treated as a one-quarter change.
    """
    panel = add_ratios(panel)
    quarters = sorted(panel["quarter"].unique())
    columns = ["cu_number", "delinq_rate", "nw_ratio", "net_worth", "total_assets"]
    pairs = []
    for previous, base, following in zip([None, *quarters], quarters, quarters[1:]):
        now = panel[panel["quarter"] == base]
        later = panel.loc[panel["quarter"] == following, columns]
        # Left join: a credit union with no later filing is kept, flagged, and
        # counted, rather than disappearing.
        pair = now.merge(later, on="cu_number", how="left", suffixes=("", "_next"),
                         validate="one_to_one", indicator=True)
        pair["has_next"] = pair.pop("_merge") == "both"
        if previous is not None:
            earlier = panel.loc[panel["quarter"] == previous, columns]
            pair = pair.merge(earlier, on="cu_number", how="left",
                              suffixes=("", "_prev"), validate="one_to_one")
        pairs.append(pair.assign(next_quarter=following))
    out = pd.concat(pairs, ignore_index=True)

    for ratio, change in [("delinq_rate", "d_delinq"), ("nw_ratio", "d_nw")]:
        # Rounded so that a change exactly on a threshold is not lost to
        # floating-point error (e.g. 0.4999999 instead of 0.5).
        out[change] = (out[f"{ratio}_next"] - out[ratio]).round(9)
        out[f"{change}_prev"] = (out[ratio] - out[f"{ratio}_prev"]).round(9)
    return out


def apply_size_filter(transitions: pd.DataFrame, min_assets: float) -> pd.DataFrame:
    """Keep rows by total assets at t: size at t+1 would not be known yet."""
    return transitions[transitions["total_assets"] >= min_assets]


def fit_rules(transitions: pd.DataFrame, tail: float = 0.10) -> dict[str, dict]:
    """Candidate thresholds in percentage points.

    A row is positive if delinquency rises by at least `delinq_rise` OR the net
    worth ratio falls by at least `nw_fall`. The quantile rule's cut-offs are
    estimated from the rows passed in, which must be training rows.
    """
    labelled = transitions.dropna(subset=["d_delinq", "d_nw"])
    return {
        "A: 0.50pp either": {"delinq_rise": 0.50, "nw_fall": 0.50},
        "B: 1.00pp either": {"delinq_rise": 1.00, "nw_fall": 1.00},
        f"C: worst {tail:.0%} of either": {
            "delinq_rise": float(labelled["d_delinq"].quantile(1 - tail)),
            "nw_fall": float(-labelled["d_nw"].quantile(tail)),
        },
    }


def label(transitions: pd.DataFrame, rule: dict, suffix: str = "") -> pd.DataFrame:
    """Flags for each signal and for either. NaN where a change is undefined.

    suffix="" labels t -> t+1; suffix="_prev" labels t-1 -> t.
    """
    d_delinq = transitions[f"d_delinq{suffix}"]
    d_nw = transitions[f"d_nw{suffix}"]
    defined = d_delinq.notna() & d_nw.notna()
    net_worth_signal = d_nw <= -rule["nw_fall"]
    if rule.get("require_dollar_fall"):
        # The ratio also drops when assets grow, so ask for a real fall in dollars
        # over the same pair of quarters.
        if suffix:
            dollar_change = transitions["net_worth"] - transitions["net_worth_prev"]
        else:
            dollar_change = transitions["net_worth_next"] - transitions["net_worth"]
        net_worth_signal &= dollar_change < 0
    flags = pd.DataFrame(
        {
            "delinquency": d_delinq >= rule["delinq_rise"],
            "net_worth": net_worth_signal,
        }
    )
    flags["either"] = flags["delinquency"] | flags["net_worth"]
    return flags.astype(float).where(defined)


def positive_share(transitions: pd.DataFrame, rules: dict) -> pd.DataFrame:
    """Percent positive per base quarter (rows) and rule (columns)."""
    keys = [transitions["quarter"], transitions["next_quarter"]]
    return pd.DataFrame(
        {name: 100 * label(transitions, rule)["either"].groupby(keys).mean()
         for name, rule in rules.items()}
    )


def persistence_scores(transitions: pd.DataFrame, rule: dict) -> pd.DataFrame:
    """Predict "label(t -> t+1) = label(t-1 -> t)" and score it.

    Only rows where both labels exist are scored. The first base quarter has no
    earlier change inside the training window, so it drops out.
    """
    scored = pd.DataFrame(
        {
            "quarter": transitions["quarter"],
            "actual": label(transitions, rule)["either"],
            "predicted": label(transitions, rule, "_prev")["either"],
        }
    ).dropna()

    def score(frame: pd.DataFrame) -> dict:
        actual, predicted = frame["actual"] == 1, frame["predicted"] == 1
        hits = (actual & predicted).sum()
        precision = hits / predicted.sum() if predicted.sum() else float("nan")
        recall = hits / actual.sum() if actual.sum() else float("nan")
        base = actual.mean()
        return {
            "rows": len(frame),
            "positive_%": 100 * base,
            "precision_%": 100 * precision,
            "recall_%": 100 * recall,
            "f1": 2 * hits / (actual.sum() + predicted.sum()),
            # How many times better than picking rows at random.
            "lift": precision / base,
            "accuracy_%": 100 * (actual == predicted).mean(),
            "always_negative_accuracy_%": 100 * (1 - base),
        }

    rows = {quarter: score(frame) for quarter, frame in scored.groupby("quarter")}
    rows["pooled"] = score(scored)
    return pd.DataFrame(rows).T.astype({"rows": int})
