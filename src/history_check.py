"""Checks on whether older NCUA quarters have the same tables and nine accounts.

This is a data check only: it builds no labels, features or models, and it does
not choose what to use. Every function takes one extracted quarter folder.
"""

import difflib
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_load import KEYS, load_data_table, read_ncua_table

# The nine accounts the project uses, and the table each lives in (see docs/decision_log.md).
NINE = {
    "ACCT_010": "FS220", "ACCT_018": "FS220", "ACCT_025B": "FS220",
    "ACCT_041B": "FS220", "ACCT_550": "FS220", "ACCT_551": "FS220",
    "ACCT_661A": "FS220A", "ACCT_997": "FS220A", "ACCT_998": "FS220A",
}
YEAR_TO_DATE = ["ACCT_550", "ACCT_551", "ACCT_661A"]
TABLES = ["FOICU", "FS220", "FS220A"]
MODEL_MIN_ASSETS = 10_000_000  # D3.5: the population the model is built for


def find_file(quarter_dir: Path, name: str) -> Path | None:
    """Older zips use lower-case names (foicu.txt); match ignoring case."""
    wanted = f"{name}.txt".lower()
    matches = [p for p in Path(quarter_dir).iterdir() if p.name.lower() == wanted]
    return matches[0] if matches else None


def load_tables(quarter_dir: Path) -> tuple[dict, dict]:
    """The three data tables (upper-cased columns) and a status for each file."""
    tables, status = {}, {}
    for name in [*TABLES, "AcctDesc"]:
        path = find_file(quarter_dir, name)
        if path is None:
            status[name] = "missing"
            continue
        try:
            tables[name] = (read_ncua_table(path) if name == "AcctDesc"
                            else load_data_table(path))
            status[name] = "ok"
        except Exception as error:  # noqa: BLE001 - report the reason, do not stop
            status[name] = f"failed to load: {type(error).__name__}"
    return tables, status


def join_check(tables: dict) -> dict:
    """Does the one-to-one join on CU_NUMBER + CYCLE_DATE still hold?

    An outer join with an indicator, so a credit union missing from one table
    is counted instead of silently dropped. validate= fails on repeated keys.
    """
    if not all(name in tables for name in TABLES):
        return {"join": "not possible (table missing)"}
    merged = tables["FOICU"][KEYS]
    try:
        for name in ["FS220", "FS220A"]:
            merged = merged.merge(tables[name][KEYS], on=KEYS, how="outer",
                                  validate="one_to_one", indicator=True)
            unmatched = int((merged["_merge"] != "both").sum())
            if unmatched:
                return {"join": f"{unmatched} unmatched keys against {name}"}
            merged = merged.drop(columns="_merge")
    except pd.errors.MergeError as error:
        return {"join": f"fails: {error}"}
    return {"join": "one-to-one, no unmatched keys"}


def reporting_dates(tables: dict) -> list[str]:
    """Distinct year-month values of CYCLE_DATE across the three data tables."""
    seen = set()
    for name in TABLES:
        if name in tables:
            dates = pd.to_datetime(tables[name]["CYCLE_DATE"], format="%m/%d/%Y %H:%M:%S")
            seen |= set(dates.dt.strftime("%Y-%m"))
    return sorted(seen)


def normalise(text) -> str:
    """Collapse whitespace so only wording differences count."""
    return re.sub(r"\s+", " ", str(text)).strip() if pd.notna(text) else ""


def definitions(tables: dict) -> pd.DataFrame:
    """Table, name and description of each of the nine codes, from AcctDesc."""
    desc = tables["AcctDesc"].copy()
    desc.columns = desc.columns.str.upper()
    desc["CODE"] = desc["ACCOUNT"].str.upper().str.strip()
    rows = {}
    for code in NINE:
        found = desc[desc["CODE"] == code]
        rows[code] = ({"in_acctdesc": False, "table": "", "name": "", "description": ""}
                      if found.empty else
                      {"in_acctdesc": True, "table": normalise(found.iloc[0]["TABLENAME"]),
                       "name": normalise(found.iloc[0]["ACCTNAME"]),
                       "description": normalise(found.iloc[0]["ACCTDESC"])})
    return pd.DataFrame(rows).T


def definition_differences(now: pd.DataFrame, reference: pd.DataFrame) -> dict:
    """code -> list of fields (table, name, description) that differ from reference."""
    out = {}
    for code in NINE:
        fields = [f for f in ["table", "name", "description"] if now.loc[code, f] != reference.loc[code, f]]
        if not now.loc[code, "in_acctdesc"]:
            fields = ["not in AcctDesc"]
        out[code] = fields
    return out


def nearest_in_acctdesc(tables: dict, reference: pd.DataFrame, code: str, top: int = 3) -> pd.DataFrame:
    """Candidates for a missing code: closest names to the 2026-06 name.

    Similarity is only a way to list candidates. Nothing here says one is the
    same quantity.
    """
    desc = tables["AcctDesc"].copy()
    desc.columns = desc.columns.str.upper()
    target = reference.loc[code, "name"].lower()
    desc["similarity"] = [difflib.SequenceMatcher(None, target, normalise(n).lower()).ratio()
                          for n in desc["ACCTNAME"]]
    best = desc.nlargest(top, "similarity")
    return best[["ACCOUNT", "TABLENAME", "ACCTNAME", "ACCTDESC", "similarity"]]


def nine_frame(tables: dict) -> pd.DataFrame:
    """The nine columns for each credit union, NaN where a column is absent."""
    frame = tables["FS220"][KEYS].copy()
    for code, table in NINE.items():
        frame[code] = (tables[table].set_index(KEYS)[code].reindex(pd.MultiIndex.from_frame(frame[KEYS])).to_numpy()
                       if code in tables[table].columns else np.nan)
    return frame


def fill_rates(frame: pd.DataFrame) -> pd.DataFrame:
    """Percent of credit unions with a missing or a zero value, per account.

    A column can exist and still be unused: ACCT_602 was zero for over half of
    filers (D2.1), which only a zero count shows.
    """
    columns = list(NINE)
    out = pd.DataFrame({"missing_%": 100 * frame[columns].isna().mean(),
                        "zero_%": 100 * frame[columns].eq(0).mean()})
    return out


def basis_point_check(frame: pd.DataFrame) -> dict:
    """Is ACCT_998 in basis points (1164 = 11.64%) as in 2026-06?

    Compares it with net worth / total assets read as basis points and as
    percent; the smaller median gap says which unit fits.
    """
    sane = frame[(frame["ACCT_010"] > 0) & frame["ACCT_998"].notna()]
    computed_percent = 100 * sane["ACCT_997"] / sane["ACCT_010"]
    gap_bp = (sane["ACCT_998"] / 100 - computed_percent).abs().median()
    gap_percent = (sane["ACCT_998"] - computed_percent).abs().median()
    return {"median_gap_if_basis_points_pp": gap_bp, "median_gap_if_percent_pp": gap_percent,
            "basis_points": bool(gap_bp < gap_percent)}


def ytd_summary(frame: pd.DataFrame) -> dict:
    """Median of each year-to-date account, and charge-offs as % of loans.

    Scaled by loans so that quarters with different numbers of credit unions
    can be compared. For a year-to-date account this ratio should be about
    1x one quarter's amount in March, 2x in June, 3x in September, 4x in December.
    """
    big = frame[frame["ACCT_010"] >= MODEL_MIN_ASSETS]
    out = {}
    for label, part in [("all", frame), ("10M+", big)]:
        for code in YEAR_TO_DATE:
            out[f"median {code} ({label})"] = part[code].median()
    loans = big["ACCT_025B"].where(big["ACCT_025B"] > 0)
    out["median ACCT_550 / loans, % (10M+)"] = (100 * big["ACCT_550"] / loans).median()
    out["median ACCT_661A / assets, % (10M+)"] = (100 * big["ACCT_661A"] / big["ACCT_010"]).median()
    return out


def check_quarter(quarter_dir: Path, reference_defs: pd.DataFrame | None) -> dict:
    """Everything for one quarter in one dict (tables themselves are returned too)."""
    tables, status = load_tables(quarter_dir)
    result = {"quarter": Path(quarter_dir).name, "status": status}
    if status.get("FS220") != "ok" or status.get("FS220A") != "ok" or "FOICU" not in tables:
        return {**result, "tables": tables}
    result.update(join_check(tables))
    result["rows"] = {n: len(tables[n]) for n in TABLES}
    result["dates"] = reporting_dates(tables)
    result["present"] = {c: c in tables[t].columns for c, t in NINE.items()}
    result["defs"] = definitions(tables) if "AcctDesc" in tables else None
    if reference_defs is not None and result["defs"] is not None:
        result["def_diff"] = definition_differences(result["defs"], reference_defs)
    result["frame"] = nine_frame(tables)
    return {**result, "tables": tables}
