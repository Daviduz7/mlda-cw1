"""Preprocessing choices: one table and one timeline; the recorded text is under "More detail"."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # app/ folder, so "import common" works
import pandas as pd
import plotly.express as px
import streamlit as st

import common
from src.labels import SPLITS

periods = {name: f"{q[0]} to {q[-1]}" for name, q in SPLITS.items()}

st.title("Preprocessing choices")
st.subheader("We used only what was known at the time, and always tested on later quarters than the model learned from.")

steps = [
    ("Join the files", "Matched three files one-to-one and stopped on any mismatch; picked the right income column",
     "No credit union is silently lost; the first income column tried was zero for most filers"),
    ("Missing values", "Filled with the middle value (median) of the training data",
     "Very few gaps, and the median is not pulled by extreme values"),
    ("Extreme values", "Kept every row; limited and rescaled them for logistic regression only",
     "Trouble is often extreme; the tree-based models are not disturbed by it"),
    ("Inputs", "11 ratios and recent changes, plus type and low-income flag",
     "Comparable across sizes, and nothing comes from the future"),
    ("What counts as \"got worse\"",
     "Late loans up 0.5 points, or net worth ratio down 0.5 points while net worth itself also falls",
     "The ratio can fall just because assets grow"),
    ("Size filter", "Only credit unions with USD 10 million or more in assets",
     "The ratios of very small ones swing too much from quarter to quarter"),
    ("Split by time", f"Learn {periods['train']}; compare {periods['validation']}; test {periods['test']}",
     "A forecast must be judged on periods it has not seen"),
    ("Stopped filing", "Left out", "Their next quarter cannot be seen (a limitation: they looked weaker)"),
]
st.table(pd.DataFrame(steps, columns=["step", "what we did", "why"]).set_index("step"))
st.caption("Net worth ratio: the capital cushion as a share of assets. Logistic regression: a simple weighted-sum model.")

bounds = []
for name, quarters in SPLITS.items():
    start = pd.Period(quarters[0], "M").to_timestamp()
    end = (pd.Period(quarters[-1], "M") + 3).to_timestamp(how="end")  # includes the quarter being predicted
    bounds.append({"part": {"train": "learn", "validation": "compare", "test": "test"}[name], "start": start, "end": end})
timeline = px.timeline(pd.DataFrame(bounds), x_start="start", x_end="end", y="part", color="part",
                       title="The three parts in time order", category_orders={"part": ["learn", "compare", "test"]})
timeline.update_yaxes(title=None)
timeline.update_layout(showlegend=False)
st.plotly_chart(timeline, width="stretch")

with st.expander("More detail: rows in each part"):
    summary = common.read_app_csv("quarter_summary.csv").groupby("split").agg(
        rows=("rows", "sum"), got_worse=("positives", "sum"))
    summary["% got worse"] = (100 * summary["got_worse"] / summary["rows"]).round(1)
    st.dataframe(summary.loc[list(SPLITS)])

with st.expander("More detail: the decisions as recorded (cleaning and inputs)"):
    common.show_log("D2.2", "D2.1", "D2.3", "D2.5", "D4.1", "D4.2", "D4.3", "D4.4")

with st.expander("More detail: the decisions as recorded (label, size, time and leavers)"):
    common.show_log("D3.3", "D3.4", "D3.5", "D3.8", "D3.6", "D3.7")
    st.markdown("The check on credit unions that stopped filing (D3.7) has **not been run**.")

common.footer()
