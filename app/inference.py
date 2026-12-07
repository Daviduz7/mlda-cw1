"""Scoring tool: where does one credit union stand among others of its size?"""

import pandas as pd
import streamlit as st

import common
from src.final_model import size_band

PLAIN = {
    "delinq_rate": "Late loans (% of loans 60+ days late)",
    "nw_ratio": "Capital cushion (net worth as % of assets)",
    "d_delinq_prev": "Change in late loans since last quarter (points)",
    "d_nw_prev": "Change in capital cushion since last quarter (points)",
    "net_charge_off_rate": "Loans written off, net (% of loans, yearly rate)",
    "return_on_assets": "Profit as % of assets (yearly rate)",
    "loan_to_share": "Loans as % of members' savings",
    "loans_to_assets": "Loans as % of assets",
    "asset_growth": "Asset growth since last quarter (%)",
    "loan_growth": "Loan growth since last quarter (%)",
    "log10_assets": "Size: log10 of total assets in dollars",
}


def cutoff_flag(rows: pd.DataFrame, band: str, flag: str, score: float) -> bool:
    """Would this score make the list? Compare with the lowest score on that band's list."""
    listed = rows[(rows["size_band"] == band) & rows[flag]]["probability"]
    return bool(len(listed)) and score >= listed.min()


def show_result(score: float, rows: pd.DataFrame, band: str, quarter: str, flags=None) -> None:
    """Position in the size group, and whether it is on the short or the longer list."""
    if band == "nan":
        st.warning("Assets are under USD 10 million. The model was built only for USD 10 million and above.")
        return
    same = rows[rows["size_band"] == band]["probability"]
    position = int((same > score).sum()) + 1
    higher = float((same < score).mean())
    st.metric(f"Position among {common.BANDS[band]} credit unions (1 = check first)", f"{position:,} of {len(same):,}")
    st.progress(higher, text=f"Ranked higher than {higher:.0%} of similar-size credit unions in {quarter}")
    short, longer = flags if flags else (cutoff_flag(rows, band, "alert_base", score),
                                         cutoff_flag(rows, band, "alert_2x", score))
    if short:
        st.warning(f"**On the short list** for {quarter}: among the first to look at.")
    elif longer:
        st.info(f"**On the longer list only** for {quarter} (the list twice as long).")
    else:
        st.success(f"**Not on either list** for {quarter}.")


def typed_values(pipeline, features: list, rows: pd.DataFrame, quarter: str) -> None:
    """Type the inputs by hand; they start at the middle values of the chosen quarter."""
    values = {}
    left, right = st.columns(2)
    for i, name in enumerate(f for f in features if f in PLAIN):
        column = left if i % 2 == 0 else right
        values[name] = column.number_input(PLAIN[name], value=float(rows[name].median()), format="%.4f", key=name)
    values["cu_type"] = left.selectbox("Credit union type (regulator's code)", sorted(rows["cu_type"].unique()))
    values["limited_inc"] = right.selectbox("Low-income flag (regulator's code)", sorted(rows["limited_inc"].unique()))
    assets = 10 ** values["log10_assets"]
    st.caption(f"This size is about USD {assets:,.0f} in total assets.")
    score = float(pipeline.predict_proba(pd.DataFrame([values])[features])[:, 1][0])
    show_result(score, rows, size_band(pd.Series([assets])).iloc[0], quarter)
    st.caption(f"Raw model score {score:.4f}. It is used only to rank; it is not a probability.")


def render() -> None:
    pipeline, rule = common.frozen_model()  # load_frozen checks the file's fingerprint first
    features = rule["features"]
    data = common.scores()
    quarters = sorted(data["quarter"].unique())

    left, right = st.columns(2)
    # The latest filing is the default: it has no known outcome, so this is genuine "new" scoring.
    quarter = left.selectbox("Quarter", quarters, index=len(quarters) - 1, key="quarter")
    rows = data[data["quarter"] == quarter].reset_index(drop=True)
    text = right.text_input("Search by name (optional)", "", key="search")
    found = rows[rows["cu_name"].str.contains(text, case=False, na=False, regex=False)]
    if found.empty:
        st.info("No credit union matches that name.")
        return
    index = st.selectbox("Credit union", found.index, key="cu",
                         format_func=lambda i: f"{found.loc[i, 'cu_name']} ({found.loc[i, 'state']}), no. {found.loc[i, 'cu_number']}")
    stored = found.loc[index]
    score = float(pipeline.predict_proba(found.loc[[index], features])[:, 1][0])
    show_result(score, rows, stored["size_band"], quarter, flags=(stored["alert_base"], stored["alert_2x"]))
    if pd.isna(stored["label"]):
        st.markdown("What happened next quarter: **not known yet**.")
    else:
        st.markdown(f"What actually happened next quarter: it **{'got worse' if stored['label'] == 1 else 'did not get worse'}**.")

    with st.expander("More detail: this credit union's inputs and score"):
        st.dataframe(pd.DataFrame({"input": [PLAIN.get(f, f) for f in features],
                                   "value": [stored[f] for f in features]}), hide_index=True)
        st.caption(f"Raw model score {score:.4f} (stored score {stored['probability']:.4f}). It is used only to rank; "
                   f"it is not a probability. Model file fingerprint checked: {rule['model_sha256'][:16]}.")
    with st.expander("More detail: type your own values"):
        typed_values(pipeline, features, rows, quarter)
