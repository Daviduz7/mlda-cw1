"""Checks that compare quarters with each other, before they are stacked."""

from pathlib import Path

import pandas as pd

from src.audit import rule_report
from src.data_load import FS220_ACCOUNTS, FS220A_ACCOUNTS, load_quarter, read_ncua_table

TABLES = ["FOICU.txt", "FS220.txt", "FS220A.txt"]
ACCOUNTS = {**FS220_ACCOUNTS, **FS220A_ACCOUNTS}


def column_drift(quarter_dirs: list[Path]) -> pd.DataFrame:
    """Compare each table's columns with the previous quarter.

    Names are compared as published, before upper-casing, so that a change of
    spelling is reported separately from a column appearing or disappearing.
    """
    rows, previous = [], {}
    for quarter_dir in quarter_dirs:
        for table in TABLES:
            raw = list(read_ncua_table(quarter_dir / table).columns)
            now = {name.upper(): name for name in raw}
            if table in previous:
                before = previous[table]
                rows.append(
                    {
                        "quarter": quarter_dir.name,
                        "table": table,
                        "columns": len(raw),
                        "added": sorted(now.keys() - before.keys()),
                        "removed": sorted(before.keys() - now.keys()),
                        "respelled": sorted(
                            f"{before[k]} -> {now[k]}"
                            for k in now.keys() & before.keys()
                            if now[k] != before[k]
                        ),
                    }
                )
            previous[table] = now
    return pd.DataFrame(rows)


def account_definitions(quarter_dir: Path) -> pd.DataFrame:
    """AcctDesc rows for the accounts we use.

    A code can keep its column name while its meaning changes, which a column
    comparison would never show.
    """
    desc = read_ncua_table(quarter_dir / "AcctDesc.txt")
    desc.columns = desc.columns.str.upper()
    desc["ACCOUNT"] = desc["ACCOUNT"].str.upper().str.strip()
    wanted = desc[desc["ACCOUNT"].isin(ACCOUNTS)]
    return wanted.set_index("ACCOUNT")[["TABLENAME", "ACCTNAME", "ACCTDESC"]].sort_index()


def load_all_quarters(quarter_dirs: list[Path]) -> pd.DataFrame:
    """Load and stack every quarter, checking each file holds the right date."""
    frames = []
    for quarter_dir in quarter_dirs:
        frame = load_quarter(quarter_dir)
        dates = frame["cycle_date"].dt.strftime("%Y-%m").unique().tolist()
        if dates != [quarter_dir.name]:
            raise ValueError(f"{quarter_dir.name} contains reporting dates {dates}")
        frames.append(frame.assign(quarter=quarter_dir.name))
    return pd.concat(frames, ignore_index=True)


def quarter_counts(panel: pd.DataFrame) -> pd.DataFrame:
    """Credit unions per quarter, and how many left or arrived since the last one."""
    rows, previous, seen = [], None, set()
    for quarter, frame in panel.groupby("quarter", sort=True):
        ids = set(frame["cu_number"])
        row = {"quarter": quarter, "credit_unions": len(ids)}
        if previous is not None:
            row["left"] = len(previous - ids)
            row["arrived"] = len(ids - previous)
            # Arrived but seen earlier = a gap in that institution's history,
            # which would break "next quarter" calculations.
            row["returned_after_gap"] = len((ids - previous) & seen)
        rows.append(row)
        previous, seen = ids, seen | ids
    out = pd.DataFrame(rows).set_index("quarter")
    return out.astype("Int64")


def zero_rates(panel: pd.DataFrame) -> pd.DataFrame:
    """Percentage of credit unions reporting exactly 0, per account and quarter."""
    return panel[list(ACCOUNTS.values())].eq(0).groupby(panel["quarter"]).mean().mul(100)


def rules_by_quarter(panel: pd.DataFrame) -> pd.DataFrame:
    """The single-quarter audit rules, run separately on every quarter."""
    reports = {
        quarter: rule_report(frame).set_index(["severity", "rule"])["rows"]
        for quarter, frame in panel.groupby("quarter", sort=True)
    }
    return pd.DataFrame(reports)
