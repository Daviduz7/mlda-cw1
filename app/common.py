"""Helpers shared by every page: files, cached loading, plain-words text.

The app reads only small saved files. It never reads the raw NCUA data, never
fits anything and makes no network calls.
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # so that "import src" works on Streamlit Cloud too

DATA = ROOT / "app" / "data"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

# Streamlit reads text between two dollar signs as maths, so the app writes "USD" instead.
BANDS = {"All": "All sizes", "$10-50M": "USD 10-50M", "$50-100M": "USD 50-100M",
         "$100-500M": "USD 100-500M", ">=$500M": "USD 500M and above"}
# One colour for the model and grey for the lazy guess, on every chart.
MODEL_COLOUR, LAZY_COLOUR = "#0068c9", "#a3a8b4"
METHODS = {"logistic regression": "Logistic regression", "random forest": "Random forest",
           "boosting": "Boosting (final model)", "persistence": "Same as last quarter"}

TRIAGE = ("The score **ranks credit unions by their chance of getting worse next quarter**. It is a triage list "
          "(what to look at first), **not an alarm**. It **does not predict failure**, and the score is not a probability.")
PRECISION = "**Precision**: of the credit unions on the list, the share that really got worse."
RECALL = "**Recall** (also called TPR): of all the credit unions that got worse, the share the list caught."
LAZY = "**Same as last quarter** (persistence), the lazy guess: list a credit union only if it got worse last quarter."
AUC = "**AUC**: how well a ranking puts trouble ahead of no trouble; 0.5 is guessing, 1.0 is perfect."


def plain(text: str) -> str:
    """Make recorded text safe to display: a bare dollar sign would start LaTeX."""
    return text.replace("$", "\\$")


def footer() -> None:
    st.caption("Coursework model built on public data. It is not a supervisory tool and must not be used to judge "
               "any real credit union. Student ID 18855.")


@st.cache_data
def read_app_csv(name: str) -> pd.DataFrame:
    """A small summary file in app/data/."""
    return pd.read_csv(DATA / name)


def test_results() -> pd.DataFrame:
    """Saved test results of every method (a copy of reports/test_metrics_all_models.csv)."""
    return read_app_csv("test_metrics_all_models.csv")


def result(band: str, k: int, method: str) -> pd.Series:
    """One row of the test results: size band, list size k (1 or 2), method."""
    table = test_results()
    return table[(table["band"] == band) & (table["k"] == k) & (table["forecaster"] == method)].iloc[0]


@st.cache_data
def scores() -> pd.DataFrame:
    """The scored credit unions (test quarters and the latest filing)."""
    from src.app_data import read_app_data  # reads at full precision on purpose (D5.7)

    return read_app_data()


@st.cache_resource
def frozen_model():
    """The frozen pipeline and its rule. load_frozen refuses a changed model file."""
    from src.final_model import load_frozen

    return load_frozen()


@st.cache_data
def decision_log() -> dict:
    """{id: (decision, alternatives, justification)} read from docs/decision_log.md."""
    rows = {}
    for line in (ROOT / "docs" / "decision_log.md").read_text().splitlines():
        if line.startswith("| D"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) == 4:  # a row with a stray "|" inside would not parse; skip it
                rows[cells[0]] = tuple(cells[1:])
    return rows


def show_log(*row_ids: str) -> None:
    """The recorded decisions, for readers who open a 'More detail' block."""
    for row_id in row_ids:
        decision, _, why = decision_log()[row_id]
        st.markdown(f"**{row_id}.** {plain(decision)}  \n*Why:* {plain(why)}")


def show_figure(name: str, caption: str) -> None:
    path = FIGURES / name
    if path.exists():
        st.image(str(path), caption=caption)
