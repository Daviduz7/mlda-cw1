"""The final labelled table (decisions D3.3 to D3.9 in docs/decision_log.md).

Rebuild from the repo root with:
    python -m src.labels
"""

import pandas as pd

from src.data_download import PROJECT_ROOT, RAW_DIR, quarter_range
from src.multi_quarter import load_all_quarters
from src.target import build_transitions, label, persistence_scores

ALL_QUARTERS = quarter_range("2023-03", "2026-06")
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# Starting quarter t of each split. The label of a row looks one quarter ahead.
SPLITS = {
    "train": quarter_range("2023-06", "2024-12"),
    "validation": quarter_range("2025-03", "2025-06"),
    "test": quarter_range("2025-09", "2026-03"),
}
FINAL_RULE = {"delinq_rise": 0.50, "nw_fall": 0.50, "require_dollar_fall": True}
MIN_ASSETS = 10_000_000


def load_panel() -> pd.DataFrame:
    return load_all_quarters([RAW_DIR / q for q in ALL_QUARTERS])


def eligible_transitions(panel: pd.DataFrame) -> pd.DataFrame:
    """All rows in a split that pass the size filter, with their split name.

    Includes the rows that cannot be labelled, so they can be counted and used
    in the leaver sensitivity check (D3.7).
    """
    split_of = {q: name for name, quarters in SPLITS.items() for q in quarters}
    rows = build_transitions(panel)
    rows = rows.assign(split=rows["quarter"].map(split_of))
    return rows[rows["split"].notna() & (rows["total_assets"] >= MIN_ASSETS)]


def labelled_rows(eligible: pd.DataFrame) -> pd.DataFrame:
    """Eligible rows with a defined label, plus last quarter's label."""
    now = label(eligible, FINAL_RULE)
    before = label(eligible, FINAL_RULE, "_prev")
    # The first training row's previous change starts in 2023-03, outside the
    # training period, so it is not used for the baseline (D3.2).
    before.loc[eligible["quarter"] == SPLITS["train"][0]] = float("nan")
    rows = eligible.assign(
        label=now["either"],
        label_delinquency=now["delinquency"],
        label_net_worth=now["net_worth"],
        previous_label=before["either"],
    )
    return rows[rows["label"].notna()]


def final_table(panel: pd.DataFrame) -> pd.DataFrame:
    """Information known at t, plus the label.

    No value from t+1 is kept except the label itself, so a model cannot be
    given the answer by accident.
    """
    rows = labelled_rows(eligible_transitions(panel))
    columns = (
        ["cu_number", "quarter", "next_quarter", "split"]
        + [c for c in panel.columns if c not in ("cu_number", "quarter", "cycle_date")]
        + ["previous_label", "label", "label_delinquency", "label_net_worth"]
    )
    table = rows[columns].astype(
        {"label": int, "label_delinquency": int, "label_net_worth": int}
    )
    return table.sort_values(["quarter", "cu_number"]).reset_index(drop=True)


def baseline_by_split(panel: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Persistence scores per starting quarter and pooled, for each split."""
    rows = labelled_rows(eligible_transitions(panel))
    scores = {}
    for name in SPLITS:
        part = rows[rows["split"] == name]
        if name == "train":
            part = part[part["quarter"] != SPLITS["train"][0]]
        scores[name] = persistence_scores(part, FINAL_RULE)
    return scores


if __name__ == "__main__":
    table = final_table(load_panel())
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    path = PROCESSED_DIR / "labelled.csv"
    table.to_csv(path, index=False)
    print(f"Wrote {len(table):,} rows to {path.relative_to(PROJECT_ROOT)}")
