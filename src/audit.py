"""Data-quality checks for the joined panel.

The checks only count and flag rows. Nothing is dropped or altered here:
cleaning choices are made later, after the evidence has been looked at.
"""

import pandas as pd


def column_summary(panel: pd.DataFrame) -> pd.DataFrame:
    """Type, missingness, zeros and negatives for every column."""
    numeric = panel.select_dtypes("number")
    summary = pd.DataFrame(
        {
            "dtype": panel.dtypes.astype(str),
            "missing": panel.isna().sum(),
            "unique": panel.nunique(),
        }
    )
    # Zeros are counted because a column with no NaNs can still hide
    # "not reported" values that were filed as 0.
    summary["zeros"] = (numeric == 0).sum().reindex(summary.index).astype("Int64")
    summary["negatives"] = (numeric < 0).sum().reindex(summary.index).astype("Int64")
    return summary


def rule_flags(panel: pd.DataFrame) -> dict[str, tuple[str, pd.Series]]:
    """Return {rule: (severity, boolean mask of rows that break it)}.

    "impossible" cannot be true of a correct filing.
    "unusual" can be true, but needs a look before modelling.
    """
    p = panel
    return {
        "total assets <= 0": ("impossible", p.total_assets <= 0),
        "negative shares and deposits": ("impossible", p.total_shares_deposits < 0),
        "negative loans": ("impossible", p.total_loans < 0),
        "negative delinquent loans": ("impossible", p.delinquent_loans_60d < 0),
        "negative YTD charge-offs": ("impossible", p.charge_offs_ytd < 0),
        "negative YTD recoveries": ("impossible", p.recoveries_ytd < 0),
        "delinquent loans > total loans": ("impossible", p.delinquent_loans_60d > p.total_loans),
        "net worth > total assets": ("impossible", p.net_worth > p.total_assets),
        "net worth ratio > 100%": ("impossible", p.net_worth_ratio_bp > 10_000),
        # The first US credit union opened after 1900, so smaller values
        # (in practice 0) are placeholders for "unknown".
        "year opened before 1900": ("impossible", p.year_opened < 1900),
        # Possible: total assets are net of the loan-loss allowance, loans are gross.
        "total loans > total assets": ("unusual", p.total_loans > p.total_assets),
        # Possible when losses have eaten all the equity.
        "shares and deposits > total assets": ("unusual", p.total_shares_deposits > p.total_assets),
        "negative net worth": ("unusual", p.net_worth < 0),
        # The delinquency rate is undefined for these rows (division by zero).
        "zero total loans": ("unusual", p.total_loans == 0),
        # More than 1 percentage point away from the simple year-end division.
        "reported ratio differs from net_worth / total_assets by > 1pp": (
            "unusual",
            (p.net_worth_ratio_bp / 100 - 100 * p.net_worth / p.total_assets).abs() > 1,
        ),
    }


def rule_report(panel: pd.DataFrame) -> pd.DataFrame:
    """One row per rule with the number of rows that break it."""
    return pd.DataFrame(
        [
            {"rule": rule, "severity": severity, "rows": int(mask.sum())}
            for rule, (severity, mask) in rule_flags(panel).items()
        ]
    )
