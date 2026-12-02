"""The v2 labelled table: the v1 rule on the longer panel (D6.3).

Only the quarters in the splits differ from v1. The label rule, the $10M minimum
and the alert rule are v1's and are imported, not copied. Nothing here changes
src/labels.py.
"""

from fractions import Fraction

import numpy as np
import pandas as pd

from src.data_download import quarter_range
from src.labels import FINAL_RULE, MIN_ASSETS, SPLITS
from src.target import build_transitions, label

# Starting quarter t of each split. Validation and test are v1's own quarters,
# so v1 and v2 are judged on the same rows; only the training history is longer.
SPLITS_V2 = {
    "train": quarter_range("2020-06", "2024-12"),
    "validation": SPLITS["validation"],
    "test": SPLITS["test"],
}
# Refit on all earlier quarters, score each of these (D6.3, adoption rule iii).
WALK_FORWARD_QUARTERS = quarter_range("2022-06", "2025-06")
assert len(WALK_FORWARD_QUARTERS) == 13


def eligible_transitions_v2(panel: pd.DataFrame) -> pd.DataFrame:
    """Rows in a split with assets of at least $10M at t, whatever happens next."""
    split_of = {q: name for name, quarters in SPLITS_V2.items() for q in quarters}
    rows = build_transitions(panel)
    rows = rows.assign(split=rows["quarter"].map(split_of))
    return rows[rows["split"].notna() & (rows["total_assets"] >= MIN_ASSETS)]


def labelled_rows_v2(eligible: pd.DataFrame) -> pd.DataFrame:
    """Rows with a defined label, plus the label of the previous change.

    In v1 the first training quarter had no previous label (D3.2), because its
    previous change started outside the training period. In v2 the first
    starting quarter (2020-06) has a previous change inside the panel
    (2020-03 to 2020-06), so previous_label is kept wherever it can be computed.
    """
    now = label(eligible, FINAL_RULE)
    before = label(eligible, FINAL_RULE, "_prev")
    rows = eligible.assign(
        label=now["either"], label_delinquency=now["delinquency"],
        label_net_worth=now["net_worth"], previous_label=before["either"],
    )
    return rows[rows["label"].notna()]


def final_table_v2(panel: pd.DataFrame) -> pd.DataFrame:
    """Information known at t, plus the label. No value from t+1 is kept."""
    rows = labelled_rows_v2(eligible_transitions_v2(panel))
    columns = (
        ["cu_number", "quarter", "next_quarter", "split"]
        + [c for c in panel.columns if c not in ("cu_number", "quarter", "cycle_date")]
        + ["previous_label", "label", "label_delinquency", "label_net_worth"]
    )
    table = rows[columns].astype({"label": int, "label_delinquency": int, "label_net_worth": int})
    return table.sort_values(["quarter", "cu_number"]).reset_index(drop=True)


def exact_label_check(panel: pd.DataFrame, table: pd.DataFrame) -> dict:
    """Recompute both label signals in exact arithmetic and compare.

    The code compares floating-point changes (rounded to 9 decimals). Here:
    - net worth ratio: whole basis points, so a fall of 0.50pp is exactly a
      difference of -50 (integers), plus a fall in net worth dollars;
    - delinquency rate: 100*d1/L1 - 100*d0/L0 >= 0.5 is decided with fractions,
      so no rounding can matter.
    Returns counts of rows that are on the boundary and of disagreements.
    """
    now = table[["cu_number", "quarter", "next_quarter", "delinquent_loans_60d", "total_loans",
                 "net_worth", "net_worth_ratio_bp", "label_delinquency", "label_net_worth"]]
    later = panel[["cu_number", "quarter", "delinquent_loans_60d", "total_loans",
                   "net_worth", "net_worth_ratio_bp"]].rename(columns={
        "quarter": "next_quarter", "delinquent_loans_60d": "dq1", "total_loans": "L1",
        "net_worth": "nw1", "net_worth_ratio_bp": "bp1"})
    rows = now.merge(later, on=["cu_number", "next_quarter"], how="left", validate="one_to_one")

    exact_delinquency, on_boundary = [], 0
    for dq0, l0, dq1, l1 in zip(rows["delinquent_loans_60d"], rows["total_loans"], rows["dq1"], rows["L1"]):
        change = Fraction(100 * int(dq1), int(l1)) - Fraction(100 * int(dq0), int(l0))
        exact_delinquency.append(change >= Fraction(1, 2))
        on_boundary += change == Fraction(1, 2)
    exact_delinquency = np.array(exact_delinquency)
    exact_net_worth = ((rows["bp1"] - rows["net_worth_ratio_bp"]) <= -50).to_numpy() & (
        rows["nw1"] < rows["net_worth"]).to_numpy()

    # How near to the boundary, using the floating-point changes the code sees.
    transitions = build_transitions(panel)[["cu_number", "quarter", "d_delinq", "d_nw"]]
    near = table[["cu_number", "quarter"]].merge(transitions, on=["cu_number", "quarter"], how="left")
    return {
        "rows": len(rows),
        "delinquency: exactly 0.50pp (equal in exact arithmetic)": int(on_boundary),
        "delinquency: within 1e-9 of 0.50 (floating point)": int(((near["d_delinq"] - 0.5).abs() <= 1e-9).sum()),
        "net worth: within 1e-9 of -0.50": int(((near["d_nw"] + 0.5).abs() <= 1e-9).sum()),
        "net worth: exactly -50 bp (equal in exact arithmetic)": int(((rows["bp1"] - rows["net_worth_ratio_bp"]) == -50).sum()),
        "delinquency label differs from exact": int((exact_delinquency != rows["label_delinquency"].to_numpy().astype(bool)).sum()),
        "net worth label differs from exact": int((exact_net_worth != rows["label_net_worth"].to_numpy().astype(bool)).sum()),
    }
