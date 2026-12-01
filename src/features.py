"""Features known at quarter t, built from the filings at t and t-1 only."""

import numpy as np
import pandas as pd

FEATURES = [
    "delinq_rate",
    "nw_ratio",
    "d_delinq_prev",
    "d_nw_prev",
    "net_charge_off_rate",
    "return_on_assets",
    "loan_to_share",
    "loans_to_assets",
    "asset_growth",
    "loan_growth",
    "log10_assets",
]
YTD_COLUMNS = ["charge_offs_ytd", "recoveries_ytd", "net_income_ytd"]


def _previous_quarter(panel: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """The same credit union's values one calendar quarter earlier.

    Matched by calendar quarter, so a gap gives NaN instead of older values.
    """
    earlier = panel[["cu_number", "quarter", *columns]].copy()
    earlier["quarter"] = (pd.PeriodIndex(earlier["quarter"], freq="M") + 3).astype(str)
    matched = panel[["cu_number", "quarter"]].merge(
        earlier, on=["cu_number", "quarter"], how="left", validate="one_to_one"
    )
    return matched[columns].set_axis(panel.index)


def quarterly_flows(panel: pd.DataFrame) -> pd.DataFrame:
    """Turn year-to-date totals into amounts for the single quarter.

    March already holds one quarter. Later quarters subtract the previous
    year-to-date figure. A result can be negative if a filer corrects an
    earlier figure.
    """
    previous = _previous_quarter(panel, YTD_COLUMNS)
    march = panel["quarter"].str.endswith("-03")
    flows = {
        column.replace("_ytd", "_q"): panel[column].where(march, panel[column] - previous[column])
        for column in YTD_COLUMNS
    }
    return pd.DataFrame(flows)


def build_features(panel: pd.DataFrame) -> pd.DataFrame:
    """One row per credit union and quarter. Ratios and changes are in percent.

    A zero denominator gives NaN rather than infinity.
    """
    panel = panel.reset_index(drop=True)
    flows = quarterly_flows(panel)

    def percent(top, bottom):
        return 100 * top / bottom.where(bottom > 0)

    out = panel[["cu_number", "quarter"]].copy()
    out["delinq_rate"] = percent(panel["delinquent_loans_60d"], panel["total_loans"])
    out["nw_ratio"] = panel["net_worth_ratio_bp"] / 100
    # Multiplied by 4 to express one quarter's flow at an annual rate.
    out["net_charge_off_rate"] = 4 * percent(
        flows["charge_offs_q"] - flows["recoveries_q"], panel["total_loans"]
    )
    out["return_on_assets"] = 4 * percent(flows["net_income_q"], panel["total_assets"])
    out["loan_to_share"] = percent(panel["total_loans"], panel["total_shares_deposits"])
    out["loans_to_assets"] = percent(panel["total_loans"], panel["total_assets"])
    # Dollar sizes are extremely skewed, so size enters on a log scale.
    out["log10_assets"] = np.log10(panel["total_assets"])

    previous = _previous_quarter(panel, ["total_assets", "total_loans"])
    out["asset_growth"] = percent(panel["total_assets"], previous["total_assets"]) - 100
    out["loan_growth"] = percent(panel["total_loans"], previous["total_loans"]) - 100

    ratios = pd.concat([panel[["cu_number", "quarter"]], out[["delinq_rate", "nw_ratio"]]], axis=1)
    last = _previous_quarter(ratios, ["delinq_rate", "nw_ratio"])
    out["d_delinq_prev"] = out["delinq_rate"] - last["delinq_rate"]
    out["d_nw_prev"] = out["nw_ratio"] - last["nw_ratio"]
    return out[["cu_number", "quarter", *FEATURES]]
