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

## Run the Streamlit app
_To be completed._

## Repository structure
- pp/: Streamlit multi-page application
- data/raw/, data/processed/: original and processed data
- 
otebooks/: analysis notebooks, numbered in order
- src/: shared code used by notebooks and app
- models/: saved trained pipelines
- 
eports/figures/: exported figures
- docs/decision_log.md: every design choice with its justification

## Licence
MIT. See LICENSE.