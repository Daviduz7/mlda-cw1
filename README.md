# MLDA CW1: End-to-End Machine Learning Project

Module: 6COSC017C-n Machine Learning and Data Analytics (CW1)
Student ID: 18855

## Status
Project set up. Dataset, analysis, models and app are added stage by stage.

## Project overview
_To be completed once the dataset and problem are chosen._

## Setup
Python 3.12. With [uv](https://docs.astral.sh/uv/):

    uv sync

Or with pip, inside a virtual environment:

    pip install -r requirements.txt

`requirements.txt` is exported from `uv.lock`; regenerate it after changing dependencies:

    uv export --format requirements-txt --no-hashes --all-groups --no-emit-project -o requirements.txt

## Run the notebooks
Download the raw data first (not stored in the repository):

    uv run python -m src.data_download 2023-03 2026-06

Then run the notebooks in `notebooks/` in number order. Notebook 07 takes several minutes.
Before notebook 08, fit and save the frozen model:

    uv run python -m src.final_model

The test split has been scored once (`src/score_test.py` refuses to run again while
`reports/test_run.json` exists); notebook 09 only reads the saved results.

## Run and deploy the app
The app is a multi-page Streamlit app. **Entry point: `app/Home.py`** (the other pages are in `app/pages/`).
It reads only small saved files (`app/data/`, `data/processed/app_scores.csv`, `models/`, `reports/`,
`docs/decision_log.md`), never the raw data, and makes no network calls.

Run locally (Python 3.12), from the repository root.

Linux or macOS:

    pip install -r requirements.txt
    python -m streamlit run app/Home.py

Windows PowerShell with uv:

    uv sync
    uv run streamlit run app/Home.py

Check the pages without a browser:

    python tests/test_app_smoke.py

Deploy on [Streamlit Community Cloud](https://share.streamlit.io) from the public GitHub repository:

1. Make sure `uv.lock` and `requirements.txt` are up to date (a stale `uv.lock` is used first by the cloud):

       uv lock
       uv export --format requirements-txt --no-hashes --all-groups --no-emit-project -o requirements.txt

2. Push the repository to GitHub (public), including the files the app needs: `app/`, `src/`, `models/`,
   `reports/`, `docs/decision_log.md`, `data/processed/app_scores.csv`, `.streamlit/config.toml`,
   `pyproject.toml`, `requirements.txt` and `uv.lock`.
3. On Community Cloud choose **New app**, pick the repository and branch, and set **Main file path** to `app/Home.py`.
4. Under **Advanced settings** choose **Python 3.12** (the version in `.python-version`), then **Deploy**.

The summary tables in `app/data/` are built from data that is not in the repository. To rebuild them
locally after downloading the raw data:

    python -m src.app_summaries
    python -m src.app_notebook_tables

## Repository structure
- `app/`: Streamlit multi-page application (`Home.py`, `pages/`, `common.py`, `inference.py`, `data/`)
- `data/raw/`, `data/processed/`: original and processed data (raw data is not stored in the repository)
- `notebooks/`: analysis notebooks, numbered in order
- `src/`: shared code used by notebooks and app
- `models/`: the saved final pipeline and its rule
- `reports/`: saved test results and figures
- `tests/`: smoke tests for the app
- `docs/decision_log.md`: every design choice with its justification

## Licence
MIT. See LICENSE.