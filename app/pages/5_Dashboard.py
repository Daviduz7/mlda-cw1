"""Dashboard: the model against the lazy guess, for a chosen list size and size group."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # app/ folder, so "import common" works
import pandas as pd
import plotly.express as px
import streamlit as st

import common

LISTS = {"Short list (base rate)": 1, "Twice as long": 2}

st.title("Dashboard")
headline = st.empty()  # the takeaway sits first on the page but depends on the controls below
left, right = st.columns(2)
choice = left.radio("List size", list(LISTS), horizontal=True)
band = right.selectbox("Size group (total assets)", list(common.BANDS), format_func=common.BANDS.get)
k = LISTS[choice]
model, lazy = common.result(band, k, "boosting"), common.result(band, k, "persistence")
headline.subheader(f"{common.BANDS[band]}: {model['Precision']:.0%} of the model's list got worse, against "
                   f"{lazy['Precision']:.0%} of the \"same as last quarter\" list.")

for title, row in [("Our model", model), ("Same as last quarter (lazy guess)", lazy)]:
    st.markdown(f"**{title}**")
    columns = st.columns(5)
    columns[0].metric("Precision", f"{row['Precision']:.1%}")
    columns[1].metric("Recall", f"{row['TPR_recall']:.1%}")
    columns[2].metric("Alerts", f"{row['alerts']:,}")
    columns[3].metric("Hits", f"{row['TP']:,}")
    columns[4].metric("Misses", f"{row['FN']:,}")
st.caption("**Alerts**: credit unions put on the list. **Hits**: listed ones that got worse. **Misses**: got worse but "
           "not listed. **Precision** = hits / alerts. **Recall** = hits / (hits + misses). The lazy guess has one fixed "
           "list, so it does not change with the list size. Three test quarters together.")

st.markdown("**By size group**")
lines = []
for name in common.BANDS:
    for method in ["boosting", "persistence"]:
        r = common.result(name, k, method)
        lines.append({"size group": common.BANDS[name], "method": common.METHODS[method], "alerts": r["alerts"],
                      "hits": r["TP"], "misses": r["FN"], "precision": r["Precision"], "recall": r["TPR_recall"]})
table = pd.DataFrame(lines)
st.dataframe(table.assign(precision=table["precision"].map("{:.1%}".format), recall=table["recall"].map("{:.1%}".format)),
             hide_index=True)

long = table.melt(id_vars=["size group", "method"], value_vars=["precision", "recall"], var_name="measure")
chart = px.bar(long, x="size group", y="value", color="method", barmode="group", facet_col="measure",
               color_discrete_sequence=[common.MODEL_COLOUR, common.LAZY_COLOUR])
chart.for_each_annotation(lambda note: note.update(text=note.text.split("=")[-1].title()))  # "measure=recall" -> "Recall"
chart.update_layout(yaxis_tickformat=".0%", yaxis_title=None, legend_title=None, legend_orientation="h", legend_y=1.15)
chart.update_xaxes(title=None)
st.plotly_chart(chart, width="stretch")

with st.expander("More detail: the list of credit unions for one quarter"):
    data = common.scores()
    quarters = sorted(data["quarter"].unique())
    quarter = st.selectbox("Quarter", quarters, index=len(quarters) - 1, key="list_quarter")
    rows = data[(data["quarter"] == quarter) & data["alert_base" if k == 1 else "alert_2x"]]
    if band != "All":
        rows = rows[rows["size_band"] == band]
    state = st.multiselect("State (empty = all)", sorted(data["state"].dropna().unique()))
    if state:
        rows = rows[rows["state"].isin(state)]
    if rows["label"].isna().all():
        st.warning(f"{quarter}: **no outcome known yet**, so these alerts cannot be checked.")
    listed = rows.sort_values("probability", ascending=False).assign(
        rank=range(1, len(rows) + 1), size=rows["size_band"].map(common.BANDS),
        outcome=rows["label"].map({1: "got worse", 0: "did not"}).fillna("not known yet"))
    listed = listed[["rank", "cu_name", "state", "size", "outcome"]].rename(columns={"cu_name": "credit union"})
    st.dataframe(listed, hide_index=True)
    st.download_button("Download this list (CSV)", listed.to_csv(index=False), file_name=f"list_{quarter}.csv")
    st.caption(common.TRIAGE)

common.footer()
