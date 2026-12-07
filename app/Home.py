"""Home: what the project is and what it achieved, in under a minute."""

import plotly.express as px
import streamlit as st

import common

st.set_page_config(page_title="Which credit unions to check first (coursework)", layout="wide")

short = common.result("All", 1, "boosting")      # the final model, short list
longer = common.result("All", 2, "boosting")     # the final model, list twice as long
lazy = common.result("All", 1, "persistence")    # "same as last quarter"
base_rate = short["positives"] / short["rows"]
list_share = short["alerts"] / short["rows"]

st.title("Which credit unions should a supervisor check first?")
st.subheader(f"Our model's short list is right about {short['Precision']:.0%} of the time, against about "
             f"{lazy['Precision']:.0%} for guessing \"same as last quarter\".")

st.markdown(
    """
**What a credit union is.** A credit union is like a small bank owned by its members: they save in it and borrow
from it. Each federally insured one in the United States sends the regulator a financial report every three months.

**What the model predicts.** It answers one question: *will this credit union's loan quality or capital cushion get
noticeably worse next quarter?* "Noticeably" means late loans rise by at least half a percentage point, or the capital
cushion falls by that much as a share of assets while also shrinking in money. Think of a health check-up: it does not
diagnose a disease, it says who should be examined first.

**Why it helps.** A supervisor cannot look closely at thousands of credit unions every quarter. A ranked list lets
limited time go first to the places where trouble is more likely.
"""
)
st.info(common.TRIAGE)

st.header("Results on three later quarters the model had never seen")
first, second, third, fourth = st.columns(4)
first.metric("Get worse in a quarter", f"{100 * base_rate:.0f} in 100")
first.caption("The base rate: how often it happens at all.")
second.metric(f"Right, on the top-{list_share:.0%} list", f"{short['Precision']:.0%}")
second.caption(f"Precision: share of listed ones that got worse. \"Same as last quarter\": {lazy['Precision']:.0%}.")
third.metric("Trouble caught", f"{short['TPR_recall']:.0%} → {longer['TPR_recall']:.0%}")
third.caption("Recall: share of all cases caught, with the short list and with a list twice as long.")
fourth.metric("Ranking skill (AUC)", f"{short['AUC']:.2f}")
fourth.caption(f"0.5 is guessing, 1.0 is perfect. The lazy guess scores {lazy['AUC']:.2f}.")

bars = {"Model: short list": short["Precision"], "Model: list twice as long": longer["Precision"],
        "Same as last quarter": lazy["Precision"]}
colours = [common.MODEL_COLOUR, common.MODEL_COLOUR, common.LAZY_COLOUR]
chart = px.bar(x=list(bars), y=list(bars.values()), text=[f"{v:.0%}" for v in bars.values()], color=list(bars),
               color_discrete_sequence=colours, title="How often a listed credit union really got worse (precision)")
chart.update_layout(showlegend=False, xaxis_title=None, yaxis_title=None, yaxis_tickformat=".0%",
                    yaxis_range=[0, 0.45])
st.plotly_chart(chart, width="stretch")
st.caption("\"Same as last quarter\" has one fixed list, about as long as the model's short list.")

st.warning(
    """
**Limits**
- The skill is **moderate**: most listed credit unions do not get worse, and the short list misses most cases.
- Only **3 test quarters**.
- Credit unions that **stopped filing** are left out.
- Credit unions with **under USD 10 million** in assets are left out.
- For the **largest** (USD 500 million and above), the model's list is **not clearly** more often right than the lazy guess.
"""
)
common.footer()
