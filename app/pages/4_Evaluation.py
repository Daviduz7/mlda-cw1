"""Evaluation: one table of every method on the test quarters; the rest under "More detail"."""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # app/ folder, so "import common" works
import pandas as pd
import streamlit as st

import common

DISCLOSURE = ("The test quarters were scored once for the final model (boosting). Logistic regression and random forest "
              "were scored on the same test rows afterwards for comparison only. Nothing was changed because of that "
              "second look.")
final = common.result("All", 1, "boosting")
lazy = common.result("All", 1, "persistence")

st.title("Evaluation")
st.subheader(f"On quarters it had never seen, the final model's short list was right about {final['Precision']:.0%} of the "
             f"time, against about {lazy['Precision']:.0%} for \"same as last quarter\".")
st.markdown(f"{common.PRECISION}  \n{common.RECALL}  \n**TNR**: of those that did not get worse, the share left off "
            f"the list.  \n{common.AUC}  \n**PR-AUC**: the average precision over every list length; higher is better.  \n{common.LAZY}")

sizes = {1: "Short (about 10%)", 2: "Twice as long"}
wanted = [(k, m) for k in (1, 2) for m in ["logistic regression", "random forest", "boosting"]] + [(1, "persistence")]
lines = []
for k, method in wanted:
    r = common.result("All", k, method)
    lines.append({"list": "Its own fixed list" if method == "persistence" else sizes[k], "method": common.METHODS[method],
                  "recall (TPR)": f"{r['TPR_recall']:.1%}", "TNR": f"{r['TNR']:.1%}", "AUC": f"{r['AUC']:.3f}",
                  "precision": f"{r['Precision']:.1%}", "PR-AUC": f"{r['PR_AUC']:.3f}"})
st.dataframe(pd.DataFrame(lines), hide_index=True)
st.markdown("**The three algorithms are very close, with no clear winner among them, and all three clearly beat the "
            "lazy guess.**")
st.info(DISCLOSURE)
st.caption(f"Test quarters 2025-09 to 2026-03: {final['rows']:,} cases, {final['positives']:,} got worse. "
           "AUC and PR-AUC do not depend on the list size.")

with st.expander("More detail: how sure are we? (95% intervals)"):
    intervals = common.read_app_csv("test_intervals_all_models.csv")
    band = st.selectbox("Size group", list(common.BANDS), format_func=common.BANDS.get)
    shown = intervals[intervals["band"] == band].drop(columns="band")
    st.dataframe(shown.round(4), hide_index=True)
    st.caption("A 95% interval is the range the difference would plausibly fall in if other credit unions had been drawn. "
               "If it includes 0, the data do not clearly separate the two. k = 1 is the short list, k = 2 the longer one. "
               "The intervals do not cover change between periods.")
    st.markdown("On all test cases, one of the comparisons between algorithms does exclude 0: logistic regression's AUC is "
                "very slightly below boosting's. Logistic regression and random forest were not compared with each other.")

with st.expander("More detail: the one-time test and the second look"):
    record = json.loads((common.REPORTS / "test_run.json").read_text())
    st.write(f"The final model was scored on {record['scored_at'][:10]}; the model file has not changed since.")
    common.show_log("D5.7")
    st.markdown(common.plain(common.decision_log()["D5.8"][0]))

with st.expander("More detail: a longer-history model we tried, which did not help"):
    st.write("A model trained on data from 2020 was compared with the final model under a rule written beforehand. "
             "It was not clearly better, so it was not adopted.")
    text = common.decision_log()["D6.5"][2]
    parts = re.split(r"(RESULTS\.|RULE\.|SENSITIVITY|LIMITATIONS\.|ALSO OBSERVED\.)", text)
    for title, body in zip(parts[1::2], parts[2::2]):
        st.markdown(f"**{title.rstrip('.').title()}** {common.plain(body.strip())}")

with st.expander("More detail: limitations"):
    st.markdown(
        """
- Only three test quarters (and two comparison quarters).
- The intervals resample credit unions, not periods.
- Credit unions that stopped filing are excluded; the check for this has not been run.
- Nothing is claimed for credit unions under USD 10 million.
- A small flaw in one input was found after the test and recorded, not fixed, so the test stayed untouched.
"""
    )

common.footer()
