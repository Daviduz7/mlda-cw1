"""The small scored file the Streamlit app reads.

Rebuild it from the frozen model (from the repo root):
    python -m src.app_data
"""

import pandas as pd

from src.final_model import load_frozen, score_rows, scoreable_rows, size_band
from src.labels import PROCESSED_DIR, SPLITS, load_panel

APP_DATA_PATH = PROCESSED_DIR / "app_scores.csv"
LATEST_QUARTER = "2026-06"


def build_app_data(panel: pd.DataFrame, pipeline, rule: dict,
                   quarters: list[str] | None = None) -> pd.DataFrame:
    """Scores for the test quarters and the latest filing.

    Training quarters are left out: scores on rows the model learned from would
    look better than the model really is. The latest quarter has no outcome yet.
    """
    quarters = quarters or [*SPLITS["test"], LATEST_QUARTER]
    scored = score_rows(scoreable_rows(panel, quarters), pipeline, rule["band_rates"])
    scored.insert(6, "size_band", size_band(scored["total_assets"]))
    for column in ["label", "previous_label"]:
        # Nullable integers: an unknown outcome stays blank, never 0.
        scored[column] = scored[column].astype("Int64")
    return scored.rename(columns={"alert base rate": "alert_base",
                                  "alert 2x base rate": "alert_2x"})


def write_app_data(app: pd.DataFrame, path=APP_DATA_PATH) -> None:
    # Full precision on purpose. The model has a split at 0.6799999999999997, so
    # rounding a stored 0.68 changes its prediction (see D5.7).
    app.to_csv(path, index=False)


def read_app_data(path=APP_DATA_PATH) -> pd.DataFrame:
    """Read with exact float parsing, so re-scoring gives the stored values."""
    return pd.read_csv(path, float_precision="round_trip",
                       dtype={"label": "Int64", "previous_label": "Int64"})


if __name__ == "__main__":
    frozen_pipeline, frozen_rule = load_frozen()
    write_app_data(build_app_data(load_panel(), frozen_pipeline, frozen_rule))
    print(f"Wrote {APP_DATA_PATH.name}")
