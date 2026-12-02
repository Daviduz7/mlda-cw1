"""v2 features (D6.3): the 11 v1 features on the longer panel, plus extras.

Every feature at quarter t is built from quarters up to t only. The v1 builder
is reused; nothing in src/features.py changes.
"""

import numpy as np
import pandas as pd

from src.features import FEATURES, _previous_quarter, build_features
from src.final_model import size_band
from src.labels import MIN_ASSETS

FEATURES_V2A = list(FEATURES)  # the 11 v1 features
# (b) changes over 2 and 4 quarters, (c) rank among peers of the same size.
EXTRA_FEATURES = [
    "d_delinq_2q", "d_delinq_4q", "d_nw_2q", "d_nw_4q",
    "delinq_rank_in_band", "nw_rank_in_band",
]
FEATURES_V2B = FEATURES_V2A + EXTRA_FEATURES

# Which quarters each feature reads. This is documentation; leakage_check()
# below tests it by deleting every later quarter and rebuilding.
QUARTERS_USED = {
    "delinq_rate": "t", "nw_ratio": "t", "net_charge_off_rate": "t and t-1 (year-to-date difference)",
    "return_on_assets": "t and t-1 (year-to-date difference)", "loan_to_share": "t",
    "loans_to_assets": "t", "log10_assets": "t", "asset_growth": "t and t-1",
    "loan_growth": "t and t-1", "d_delinq_prev": "t and t-1", "d_nw_prev": "t and t-1",
    "d_delinq_2q": "t and t-2", "d_delinq_4q": "t and t-4",
    "d_nw_2q": "t and t-2", "d_nw_4q": "t and t-4",
    "delinq_rank_in_band": "t (all credit unions in the same size band at t)",
    "nw_rank_in_band": "t (all credit unions in the same size band at t)",
}


def _lagged(frame: pd.DataFrame, columns: list[str], quarters_back: int) -> pd.DataFrame:
    """The same credit union's values `quarters_back` calendar quarters earlier.

    Matched by calendar quarter, so a gap gives NaN rather than older values.
    """
    earlier = frame[["cu_number", "quarter", *columns]].copy()
    earlier["quarter"] = (pd.PeriodIndex(earlier["quarter"], freq="M") + 3 * quarters_back).astype(str)
    matched = frame[["cu_number", "quarter"]].merge(
        earlier, on=["cu_number", "quarter"], how="left", validate="one_to_one")
    return matched[columns].set_axis(frame.index)


def build_features_v2a(panel: pd.DataFrame) -> pd.DataFrame:
    """The v1 features, with d_nw_prev built from whole basis points.

    v1 subtracted two floats (11.64 - 10.96 = 0.6799999999999997). Here the
    difference is taken on whole basis points and then divided by 100, so the
    same change always gets the same value (the flaw noted in D5.7).
    """
    panel = panel.reset_index(drop=True)
    out = build_features(panel)
    bp_before = _lagged(panel, ["net_worth_ratio_bp"], 1)["net_worth_ratio_bp"]
    out["d_nw_prev"] = (panel["net_worth_ratio_bp"] - bp_before) / 100
    return out[["cu_number", "quarter", *FEATURES_V2A]]


def build_extra_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Longer changes and peer position. NaN where the history does not exist."""
    panel = panel.reset_index(drop=True)
    loans = panel["total_loans"].where(panel["total_loans"] > 0)
    work = panel[["cu_number", "quarter"]].assign(
        delinq_rate=100 * panel["delinquent_loans_60d"] / loans,
        bp=panel["net_worth_ratio_bp"])
    out = panel[["cu_number", "quarter"]].copy()
    for quarters in (2, 4):
        before = _lagged(work, ["delinq_rate", "bp"], quarters)
        out[f"d_delinq_{quarters}q"] = work["delinq_rate"] - before["delinq_rate"]
        out[f"d_nw_{quarters}q"] = (work["bp"] - before["bp"]) / 100

    # (c) Percentile rank (0 to 1, ties averaged) among credit unions of the same
    # D5.5 size band in the same quarter. Only rows at t are ranked, so nothing
    # from t+1 enters. Credit unions below $10M have no band and are not ranked.
    ranked = panel["total_assets"] >= MIN_ASSETS
    band = size_band(panel["total_assets"])
    for name, values in [("delinq_rank_in_band", work["delinq_rate"]),
                         ("nw_rank_in_band", work["bp"] / 100)]:
        frame = pd.DataFrame({"quarter": panel["quarter"], "band": band, "value": values})[ranked]
        out[name] = frame.groupby(["quarter", "band"])["value"].rank(pct=True)
    return out[["cu_number", "quarter", *EXTRA_FEATURES]]


def build_features_v2b(panel: pd.DataFrame) -> pd.DataFrame:
    """v2a plus the extra features, one row per credit union and quarter."""
    return build_features_v2a(panel).merge(
        build_extra_features(panel), on=["cu_number", "quarter"], how="left", validate="one_to_one")


def leakage_check(panel: pd.DataFrame, quarters: list[str]) -> pd.DataFrame:
    """Delete every quarter after t, rebuild all features, compare rows at t.

    If a feature used anything later than t, its value at t would change when
    those quarters are removed. Counts the cells that differ (NaN equals NaN).
    """
    full = build_features_v2b(panel).set_index(["cu_number", "quarter"])
    rows = {}
    for quarter in quarters:
        cut = build_features_v2b(panel[panel["quarter"] <= quarter]).set_index(["cu_number", "quarter"])
        here = full.xs(quarter, level="quarter")
        there = cut.xs(quarter, level="quarter").reindex(here.index)
        same = (here == there) | (here.isna() & there.isna())
        rows[quarter] = (~same).sum()
    return pd.DataFrame(rows).T
