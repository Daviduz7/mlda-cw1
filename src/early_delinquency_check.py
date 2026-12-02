"""Is there a total for loans 1 to less than 2 months delinquent that means the
same thing in every quarter of the v2 window? (D6.3, extra feature (a).)

Evidence only. It chooses nothing: the codes are listed and compared, and the
caller decides.
"""

import numpy as np
import pandas as pd

from src.data_download import RAW_DIR
from src.data_load import load_data_table, read_ncua_table
from src.history_check import find_file, normalise

CANDIDATE = "ACCT_020B"
# Real-estate lines for 1 to < 2 months delinquent (FS220). They have values up
# to 2021-12 and are zero from 2022-03.
REAL_ESTATE_LINES = ["ACCT_751", "ACCT_755", "ACCT_771", "ACCT_775"]
LATER_BUCKETS = ["ACCT_021B", "ACCT_022B", "ACCT_023B"]  # 2-<6, 6-<12, 12+ months


def candidate_accounts(quarter: str = "2026-06") -> pd.DataFrame:
    """Accounts whose name says 1 month to less than 2 months, listed from AcctDesc."""
    desc = read_ncua_table(find_file(RAW_DIR / quarter, "AcctDesc"))
    name = desc["AcctName"].astype(str)
    hit = name.str.contains(r"1 month to less than 2|1 to < 2|1 to less than 2", case=False, regex=True)
    hit &= desc["TableName"].isin(["FS220", "FS220A"])
    out = desc.loc[hit, ["Account", "TableName", "AcctName", "AcctDesc"]].copy()
    out["kind"] = np.where(name[hit].str.startswith("Number"), "count", "amount")
    return out


def _merged(quarter: str) -> pd.DataFrame:
    folder = RAW_DIR / quarter
    fs220 = load_data_table(find_file(folder, "FS220"))
    fs220a = load_data_table(find_file(folder, "FS220A"))
    return fs220.merge(fs220a, on=["CU_NUMBER", "CYCLE_DATE"], suffixes=("", "_A"), validate="one_to_one")


def evidence(quarters: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per quarter: definition text, fill, a bucket identity, and a size check.

    Second table: median ratios (credit unions of $10M or more) with and without
    the real-estate lines, to see which version of the total is continuous.
    """
    checks, medians, first_text = [], [], None
    for quarter in quarters:
        desc = read_ncua_table(find_file(RAW_DIR / quarter, "AcctDesc"))
        row = desc[desc["Account"].str.upper().str.strip() == CANDIDATE].iloc[0]
        text = (row["TableName"], normalise(row["AcctName"]), normalise(row["AcctDesc"]))
        first_text = first_text or text
        x = _merged(quarter)
        buckets = x[LATER_BUCKETS].sum(axis=1)
        checks.append({
            "quarter": quarter, "same text as first quarter": text == first_text,
            "missing %": 100 * x[CANDIDATE].isna().mean(),
            "zero %": 100 * (x[CANDIDATE] == 0).mean(),
            "041B equals 021B+022B+023B (% of credit unions)": 100 * (x["ACCT_041B"] == buckets).mean(),
            "real-estate lines nonzero (% of credit unions)": 100 * (x[[c for c in REAL_ESTATE_LINES if c in x]].sum(axis=1) > 0).mean(),
        })
        big = x[(x["ACCT_010"] >= 10_000_000) & (x["ACCT_025B"] > 0)]
        real_estate = big[[c for c in REAL_ESTATE_LINES if c in big]].sum(axis=1)
        loans = big["ACCT_025B"]
        medians.append({
            "quarter": quarter,
            "020B / loans %": (100 * big[CANDIDATE] / loans).median(),
            "(020B + real-estate lines) / loans %": (100 * (big[CANDIDATE] + real_estate) / loans).median(),
            "041B / loans %": (100 * big["ACCT_041B"] / loans).median(),
        })
    return pd.DataFrame(checks).set_index("quarter"), pd.DataFrame(medians).set_index("quarter")
