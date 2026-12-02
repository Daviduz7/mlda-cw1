"""Read NCUA 5300 Call Report tables and join them into one tidy panel.

Shared by the notebooks and (later) the Streamlit app, so that every quarter
is loaded in exactly the same way.
"""

from pathlib import Path

import pandas as pd

# One row per credit union per reporting date.
KEYS = ["CU_NUMBER", "CYCLE_DATE"]

# Institution descriptors kept from FOICU. Street addresses and contact-person
# fields are left out: they are not predictors and include people's names.
PROFILE_COLUMNS = [
    "JOIN_NUMBER",
    "CU_NAME",
    "STATE",
    "CU_TYPE",
    "PEER_GROUP",
    "YEAR_OPENED",
    "LIMITED_INC",
    "ISMDI",
]

# Account code -> readable name. Every code was looked up in AcctDesc.txt.
FS220_ACCOUNTS = {
    "ACCT_010": "total_assets",
    "ACCT_018": "total_shares_deposits",
    "ACCT_025B": "total_loans",
    "ACCT_041B": "delinquent_loans_60d",
    "ACCT_550": "charge_offs_ytd",
    "ACCT_551": "recoveries_ytd",
}
FS220A_ACCOUNTS = {
    # ACCT_661A rather than ACCT_602: 602 is only filled in when the income is
    # not already inside Undivided Earnings, so it is zero for most filers.
    "ACCT_661A": "net_income_ytd",
    "ACCT_997": "net_worth",
    # Stored in basis points: 1164 means 11.64%.
    "ACCT_998": "net_worth_ratio_bp",
}


def read_ncua_table(path: Path) -> pd.DataFrame:
    """Read one comma-delimited NCUA text file, column names as published."""
    try:
        return pd.read_csv(path, encoding="utf-8", low_memory=False)
    except UnicodeDecodeError:
        # Some NCUA files contain Windows-era characters that are not valid UTF-8.
        return pd.read_csv(path, encoding="latin-1", low_memory=False)


def load_data_table(path: Path) -> pd.DataFrame:
    """Read a data table and upper-case its column names.

    NCUA is not consistent: FS220.txt has ACCT_010, FS220A.txt has Acct_997.
    """
    table = read_ncua_table(path)
    table.columns = table.columns.str.upper()
    return table


def load_quarter(quarter_dir: Path) -> pd.DataFrame:
    """Join FOICU, FS220 and FS220A for one extracted quarter."""
    quarter_dir = Path(quarter_dir)
    foicu = load_data_table(quarter_dir / "FOICU.txt")
    # IsMDI does not exist in files before 2022-03. Fill it with a missing value
    # (not False, which would claim the credit union is not an MDI) so that the
    # older quarters load. Files that have the column go through the same steps
    # as before.
    has_ismdi = "ISMDI" in foicu.columns
    if not has_ismdi:
        foicu["ISMDI"] = pd.array([pd.NA] * len(foicu), dtype="boolean")
    panel = foicu[KEYS + PROFILE_COLUMNS]

    for file_name, accounts in [
        ("FS220.txt", FS220_ACCOUNTS),
        ("FS220A.txt", FS220A_ACCOUNTS),
    ]:
        schedule = load_data_table(quarter_dir / file_name)[KEYS + list(accounts)]
        # An outer join with an indicator, so that a credit union missing from
        # either side stops the load instead of silently disappearing.
        # validate= raises if a key is repeated, which would multiply rows.
        panel = panel.merge(
            schedule, on=KEYS, how="outer", validate="one_to_one", indicator=True
        )
        unmatched = panel["_merge"] != "both"
        if unmatched.any():
            raise ValueError(
                f"{file_name}: {unmatched.sum()} keys do not match FOICU in {quarter_dir.name}"
            )
        panel = panel.drop(columns="_merge").rename(columns=accounts)

    # IsMDI is filed as 0/1 up to 2024-09 and as True/False from 2024-12. Stacking
    # the two silently changes the type, so convert here, refusing other values.
    if has_ismdi:
        if not panel["ISMDI"].isin([0, 1]).all():
            raise ValueError(f"Unexpected IsMDI values in {quarter_dir.name}")
        panel["ISMDI"] = panel["ISMDI"].astype(bool)

    panel["CYCLE_DATE"] = pd.to_datetime(panel["CYCLE_DATE"], format="%m/%d/%Y %H:%M:%S")
    panel.columns = panel.columns.str.lower()
    return panel.sort_values(["cu_number", "cycle_date"]).reset_index(drop=True)
