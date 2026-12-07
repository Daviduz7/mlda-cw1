"""Model and inference: look up one credit union; how the model was built is under "More detail"."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # app/ folder, so "import common" works
import plotly.express as px
import streamlit as st

import common
import inference

st.title("Model and inference")
st.subheader("Pick a credit union to see where it stands in the queue of those worth checking first.")
st.info(common.TRIAGE)
st.markdown("The final model is **boosting** (many small decision trees added one after another). It learned from "
            "quarters starting 2023-06 to 2024-12 and has not been changed since.")

inference.render()

with st.expander("More detail: the three algorithms compared (before the test)"):
    st.markdown(
        """
| algorithm | in one line |
|---|---|
| Logistic regression | a weighted sum of the inputs, with curves allowed |
| Random forest | many decision trees voting |
| Boosting (final) | small trees added one after another, each fixing the last |
"""
    )
    table = common.read_app_csv("models_validation.csv")
    table = table[~table["forecaster"].isin(["size only", "delinquency only"])]
    table = table.assign(method=table["forecaster"].replace(
        {"persistence": "Same as last quarter", "hist gradient boosting": "Boosting (final)"}))
    st.dataframe(table[["method", "roc_auc", "avg_precision", "precision_%", "recall_%"]].rename(
        columns={"roc_auc": "AUC", "avg_precision": "PR-AUC", "precision_%": "precision %", "recall_%": "recall %"}),
        hide_index=True)
    st.markdown(f"{common.AUC}  \n**PR-AUC**: the average precision over every list length; higher is better.  \n"
                f"{common.PRECISION}  \n{common.RECALL}")
    st.caption("Comparison quarters 2025-03 and 2025-06; every method lists as many credit unions as the lazy guess. "
               "Test results are on the Evaluation page.")
    common.show_figure("model1_validation_pr.png", "Precision against recall on the comparison quarters.")

with st.expander("More detail: how the settings were chosen"):
    tuning = common.read_app_csv("models_tuning.csv")
    model = st.selectbox("Five best settings of", tuning["model"].unique(), index=2)
    st.dataframe(tuning[tuning["model"] == model][["rank", "settings", "cv_ap", "cv_ap_std", "fit_ap"]], hide_index=True)
    st.caption("Settings were chosen on training data only, always predicting a later quarter. cv_ap: score on later "
               "quarters; fit_ap: score on data the model had learned from (a big gap means memorising).")
    folds = common.read_app_csv("models_folds.csv")
    folds = folds[folds["metric"] == "average precision"]
    st.plotly_chart(px.line(folds, x="fold", y="value", color="forecaster", markers=True,
                            labels={"value": "PR-AUC", "fold": "quarter predicted"}), width="stretch")

with st.expander("More detail: why boosting, and how the lists are built"):
    common.show_log("D5.1", "D5.4", "D5.5", "D5.6")

common.footer()
