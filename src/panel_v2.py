"""The longer v2 panel (2020-03 to 2026-06) and the checks that verify it.

Data only: nothing here builds labels, features or models. The v1 pipeline keeps
its own quarter list (src/labels.ALL_QUARTERS), which this module does not touch.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.data_download import RAW_DIR, quarter_range
from src.history_check import (MODEL_MIN_ASSETS, NINE, check_quarter, definition_differences,
                               fill_rates)
from src.multi_quarter import load_all_quarters, quarter_counts

# Why 2020-03: from this quarter on, the nine accounts have identical definition
# text in AcctDesc (notebook 10 / D6.1). Older quarters differ for ACCT_010 and
# ACCT_025B, and equality of the quantity was not established.
V2_QUARTERS = quarter_range("2020-03", "2026-06")
REFERENCE_QUARTER = "2026-06"
YEAR_TO_DATE = {"charge_offs_ytd": "ACCT_550", "recoveries_ytd": "ACCT_551",
                "net_income_ytd": "ACCT_661A"}


def v2_dirs() -> list[Path]:
    return [RAW_DIR / q for q in V2_QUARTERS]


def load_panel_v2() -> pd.DataFrame:
    """The stacked panel. Uses the same loader as v1, which stops on a repeated
    or unmatched key, so loading successfully is itself a join check."""
    return load_all_quarters(v2_dirs())


def consecutive_check(quarters: list[str]) -> pd.DataFrame:
    """Months between each quarter and the next; every step must be 3."""
    periods = pd.PeriodIndex(quarters, freq="M")
    steps = np.diff(periods.asi8)
    return pd.DataFrame({"quarter": quarters[1:], "months_since_previous": steps})


def inspect_raw(quarter_dirs: list[Path]) -> dict:
    """Per-quarter facts read from the raw files (not from the stacked panel).

    The big tables are dropped after the facts are taken, to keep memory small.
    """
    reference = check_quarter(RAW_DIR / REFERENCE_QUARTER, None)["defs"]
    out = {}
    for quarter_dir in quarter_dirs:
        r = check_quarter(quarter_dir, reference)
        desc = r["tables"]["AcctDesc"]
        codes = set(desc["Account"].str.upper().str.strip())
        keys = {name: r["tables"][name][["CU_NUMBER", "CYCLE_DATE"]] for name in r["rows"]}
        out[quarter_dir.name] = {
            "join": r["join"], "rows": r["rows"], "dates": r["dates"],
            "duplicate_keys": {n: int(k.duplicated().sum()) for n, k in keys.items()},
            "present": r["present"], "defs": r["defs"], "def_diff": r["def_diff"],
            "frame": r["frame"],
            "acct_rows": len(desc), "acct_columns": len(desc.columns),
            "has_status": "STATUS" in desc.columns, "acct_codes": codes,
        }
    return out


def share_tables(raw: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Percent of credit unions with a missing / zero value, per quarter and account."""
    rates = {q: fill_rates(info["frame"]) for q, info in raw.items()}
    missing = pd.DataFrame({q: r["missing_%"] for q, r in rates.items()}).T
    zero = pd.DataFrame({q: r["zero_%"] for q, r in rates.items()}).T
    return missing, zero


def with_reference_row(table: pd.DataFrame, quarter: str = REFERENCE_QUARTER) -> pd.DataFrame:
    """Put the 2026-06 values on top, so each quarter reads next to them."""
    top = table.loc[[quarter]].rename(index={quarter: f"{quarter} (reference)"})
    return pd.concat([top, table])


def zero_gap_to_same_quarter(raw: dict, quarters: list[str], reference_quarters: list[str]) -> pd.DataFrame:
    """Points outside the range of the same quarter of the year in 2023-2026.

    Zero shares of year-to-date accounts move with the quarter of the year, so
    a quarter is compared with the same calendar quarter, not with 2026-06 only.
    """
    _, zero = share_tables(raw)
    reference = zero.loc[reference_quarters]
    month = reference.index.str[5:]
    low, high = reference.groupby(month).min(), reference.groupby(month).max()
    rows = {}
    for q in quarters:
        value, lo, hi = zero.loc[q], low.loc[q[5:]], high.loc[q[5:]]
        rows[q] = (value - hi).where(value > hi, (value - lo).where(value < lo, 0.0))
    return pd.DataFrame(rows).T


def ytd_medians(panel: pd.DataFrame) -> pd.DataFrame:
    """Median year-to-date value per quarter, credit unions of $10M and above."""
    big = panel[panel["total_assets"] >= MODEL_MIN_ASSETS]
    return big.groupby("quarter")[list(YEAR_TO_DATE)].median()


def ytd_pattern(medians: pd.DataFrame) -> pd.DataFrame:
    """For each year and account: reset in March and growth through December.

    reset  = March median below the previous December's (needs that December)
    growth = March < June < September < December (needs all four quarters)
    A test that cannot be run says "not checked", never True or False.
    """
    rows = []
    for year in sorted({q[:4] for q in medians.index}):
        for column in medians.columns:
            m = lambda month: medians[column].get(f"{year}-{month}", np.nan)  # noqa: E731
            previous_dec = medians[column].get(f"{int(year) - 1}-12", np.nan)
            quarters = [m("03"), m("06"), m("09"), m("12")]
            known = [v for v in quarters if not np.isnan(v)]
            rows.append({
                "year": year, "account": YEAR_TO_DATE[column],
                "reset (Mar < previous Dec)": ("not checked" if np.isnan(previous_dec) or np.isnan(m("03"))
                                               else bool(m("03") < previous_dec)),
                "grows (Mar<Jun<Sep<Dec)": ("not checked" if len(known) < 4
                                            else bool(quarters[0] < quarters[1] < quarters[2] < quarters[3])),
                "Mar<Jun only": ("not checked" if np.isnan(m("03")) or np.isnan(m("06"))
                                 else bool(m("03") < m("06"))),
            })
    return pd.DataFrame(rows)


def ytd_per_credit_union(panel: pd.DataFrame) -> pd.DataFrame:
    """Same test credit union by credit union, for consecutive quarters.

    Within a year: share of credit unions whose value is at least last quarter's.
    March: share whose value is BELOW last December's (among those with Dec > 0).
    Restricted to $10M+ at the later quarter and present in both quarters.
    A year-to-date total can fall (corrections, losses in net income), so these
    shares are near, not equal to, 100%.
    """
    quarters = sorted(panel["quarter"].unique())
    lines = []
    for earlier, later in zip(quarters, quarters[1:]):
        a = panel[panel["quarter"] == earlier].set_index("cu_number")
        b = panel[panel["quarter"] == later].set_index("cu_number")
        b = b[b["total_assets"] >= MODEL_MIN_ASSETS]
        both = b.index.intersection(a.index)
        reset = later.endswith("-03")
        for column in YEAR_TO_DATE:
            x, y = a.loc[both, column], b.loc[both, column]
            if reset:
                kept = x > 0
                share = (y[kept] < x[kept]).mean()
                label = "March below previous December"
            else:
                share = (y >= x).mean()
                label = "not below previous quarter"
            lines.append({"from": earlier, "to": later, "account": YEAR_TO_DATE[column],
                          "test": label, "share_%": 100 * share, "credit_unions": len(both)})
    return pd.DataFrame(lines)


def account_list_changes(raw: dict) -> pd.DataFrame:
    """Size of AcctDesc per quarter, and what changed since the previous quarter."""
    rows, previous_codes, previous_defs = [], None, None
    reference = raw[REFERENCE_QUARTER]["defs"]
    for q, info in raw.items():
        row = {"quarter": q, "accounts": info["acct_rows"], "columns": info["acct_columns"],
               "STATUS column": info["has_status"]}
        if previous_codes is not None:
            row["added"] = len(info["acct_codes"] - previous_codes)
            row["removed"] = len(previous_codes - info["acct_codes"])
            changed = definition_differences(info["defs"], previous_defs)
            row["nine changed since previous"] = ",".join(c for c, f in changed.items() if f) or "none"
        row["nine differ from 2026-06"] = ",".join(c for c, f in info["def_diff"].items() if f) or "none"
        rows.append(row)
        previous_codes, previous_defs = info["acct_codes"], info["defs"]
    return pd.DataFrame(rows).set_index("quarter")


def leavers_and_arrivals(panel: pd.DataFrame) -> pd.DataFrame:
    """Credit unions per quarter, those with no filing next quarter, and arrivals."""
    counts = quarter_counts(panel)
    out = pd.DataFrame({"credit_unions": counts["credit_unions"],
                        "no_filing_next_quarter": counts["left"].shift(-1),
                        "arrived_since_previous": counts["arrived"],
                        "returned_after_gap": counts["returned_after_gap"]})
    return out


# ---------------------------------------------------------------------------
# Step 3: whole basis points for ACCT_998 (D6.3). New functions only; nothing
# above changes, so notebook 11 and the earlier checks behave as before.
# ---------------------------------------------------------------------------

def round_net_worth_ratio(panel: pd.DataFrame) -> pd.DataFrame:
    """Make net_worth_ratio_bp a whole number in every quarter.

    Three 2021 quarters store decimals (for example 1123.5826), the others whole
    basis points. Rounding to the nearest whole basis point puts all quarters on
    one footing, so changes are always differences of whole numbers. A tie (an
    exact .5) goes up; none occurs in this data. The original value stays in
    net_worth_ratio_bp_raw so the change can be audited.

    For quarters that are already whole numbers this changes nothing.
    """
    out = panel.copy()
    raw = out["net_worth_ratio_bp"]
    out["net_worth_ratio_bp_raw"] = raw
    out["net_worth_ratio_bp"] = np.floor(raw + 0.5).astype("int64")
    return out


def load_panel_v2_prepared() -> pd.DataFrame:
    """The v2 panel as used for labels and features."""
    return round_net_worth_ratio(load_panel_v2())
