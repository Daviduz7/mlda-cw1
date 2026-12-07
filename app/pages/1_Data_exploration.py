"""Data exploration: two charts up front, the rest under "More detail"."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # app/ folder, so "import common" works
import plotly.express as px
import streamlit as st

import common

sizes = common.read_app_csv("eda_size_rates.csv")
sizes["size"] = sizes["size_band"].map(common.BANDS)
quarters = common.read_app_csv("quarter_summary.csv")
train = quarters[quarters["split"] == "train"]
overall = train["positives"].sum() / train["rows"].sum()
small, large = sizes.iloc[0], sizes.iloc[-1]

st.title("Data exploration")
st.subheader(f"Small credit unions get worse far more often: {small['positive_rate_pct']:.0f} in 100, "
             f"against {large['positive_rate_pct']:.0f} in 100 for the largest.")
st.caption("\"Got worse\" = by the next quarter, late loans rose by at least half a percentage point, or the capital "
           "cushion fell by that much as a share of assets and also shrank in money. Training data only, so nothing here "
           "comes from the test quarters.")

by_size = px.bar(sizes, x="size", y="positive_rate_pct", text=sizes["positive_rate_pct"].map("{:.1f}%".format),
                 title="Share that got worse, by size (total assets)")
by_size.update_layout(xaxis_title=None, yaxis_title="% got worse")
st.plotly_chart(by_size, width="stretch")

by_quarter = px.bar(train, x="quarter", y="positive_rate_pct", text=train["positive_rate_pct"].map("{:.1f}%".format),
                    title="Share that got worse, by quarter")
by_quarter.update_layout(xaxis_title="starting quarter", yaxis_title="% got worse")
by_quarter.update_xaxes(type="category")  # otherwise "2023-06" is read as a date and the labels shift
st.plotly_chart(by_quarter, width="stretch")
st.markdown(f"Overall about **{overall:.0%}** got worse, so trouble is the rare case.")

with st.expander("More detail: the data and the nine accounts"):
    st.markdown(
        "**Source:** NCUA 5300 Call Report, quarterly, public. 14 quarters (2023-03 to 2026-06). Three files are joined "
        "one-to-one on credit union number and reporting date: FOICU (profile), FS220 and FS220A (financial statements)."
    )
    accounts = {
        "ACCT_010": "Total assets", "ACCT_018": "Shares and deposits (what members hold)",
        "ACCT_025B": "Total loans", "ACCT_041B": "Loans two or more months late",
        "ACCT_550": "Loans written off, year to date", "ACCT_551": "Money recovered on written-off loans, year to date",
        "ACCT_661A": "Net income, year to date", "ACCT_997": "Net worth (the capital cushion)",
        "ACCT_998": "Net worth ratio, in hundredths of a percent",
    }
    st.dataframe([{"account": k, "meaning": v} for k, v in accounts.items()], hide_index=True)
    counts = common.read_app_csv("credit_unions_per_quarter.csv")
    filed = px.bar(counts, x="quarter", y="credit_unions", title="Credit unions that filed each quarter")
    st.plotly_chart(filed.update_xaxes(type="category"), width="stretch")

with st.expander("More detail: what pushes a credit union into \"got worse\""):
    long = sizes.melt(id_vars="size", value_vars=["delinquency_signal_pct", "net_worth_signal_pct"],
                      var_name="signal", value_name="% of rows")
    long["signal"] = long["signal"].map({"delinquency_signal_pct": "late loans rose",
                                         "net_worth_signal_pct": "capital cushion fell"})
    st.plotly_chart(px.bar(long, x="size", y="% of rows", color="signal", barmode="group"), width="stretch")

with st.expander("More detail: statistics and distributions of the inputs"):
    summary = common.read_app_csv("eda_feature_summary.csv")
    shown = ["feature", "count", "missing", "mean", "std", "variance", "min", "50%", "max", "skew"]
    st.dataframe(summary[shown].round(3), hide_index=True)
    st.caption("Several inputs have long tails (large skew): a few extreme values pull the mean and variance.")
    common.show_figure("eda2_distributions.png", "Distributions of the inputs (1st to 99th percentile).")

with st.expander("More detail: correlations"):
    corr = common.read_app_csv("eda_correlation.csv").set_index("feature")
    st.plotly_chart(px.imshow(corr, zmin=-1, zmax=1, color_continuous_scale="RdBu_r", text_auto=".2f"), width="stretch")
    st.caption("Correlation runs from -1 to +1: how closely two numbers move together (rank-based). "
               "\"label\" is the got-worse flag; no single input is strongly related to it.")

with st.expander("More detail: how risk changes across one input"):
    rates = common.read_app_csv("eda_decile_rates.csv")
    feature = st.selectbox("Input", sorted(rates["feature"].unique()))
    one = rates[rates["feature"] == feature]
    figure = px.line(one, x="tenth", y="positive_rate_pct", markers=True,
                     labels={"tenth": "tenth (1 = lowest values)", "positive_rate_pct": "% got worse"})
    figure.add_hline(y=100 * overall, line_dash="dash", annotation_text="overall")
    st.plotly_chart(figure, width="stretch")
    st.caption("Where the line is high at both ends (a U shape), a straight-line model cannot follow it.")

common.footer()
