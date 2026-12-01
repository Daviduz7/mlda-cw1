"""Score the TEST split with the frozen model and alert rule. Runs ONCE.

    python -m src.score_test

It refuses to run again after its record file exists. Nothing is fitted or
chosen here: the model and rule are loaded from models/.
"""

import json
from datetime import datetime

import pandas as pd

from src.app_data import build_app_data, write_app_data
from src.data_download import PROJECT_ROOT
from src.final_model import (comparison_table, difference_intervals, file_hash, load_frozen,
                             MODEL_PATH, RULE_PATH, score_rows, scoreable_rows)
from src.labels import PROCESSED_DIR, SPLITS, load_panel

REPORTS = PROJECT_ROOT / "reports"
RECORD = REPORTS / "test_run.json"
METRICS = REPORTS / "test_metrics.csv"
INTERVALS = REPORTS / "test_intervals.csv"
PREDICTIONS = PROCESSED_DIR / "test_predictions.csv"


def main() -> None:
    if RECORD.exists():
        raise SystemExit(f"The test split was already scored: see {RECORD.name}. Not re-running.")
    pipeline, rule = load_frozen()
    panel = load_panel()
    scored = score_rows(scoreable_rows(panel, SPLITS["test"]), pipeline, rule["band_rates"])
    table = comparison_table(scored)
    intervals = difference_intervals(scored)
    app = build_app_data(panel, pipeline, rule)

    # Everything is computed before anything is written.
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    scored.to_csv(PREDICTIONS, index=False)
    table.to_csv(METRICS, index=False)
    intervals.to_csv(INTERVALS, index=False)
    write_app_data(app)
    record = {
        "scored_at": datetime.now().isoformat(timespec="seconds"),
        "model_sha256": file_hash(MODEL_PATH),
        "rule_sha256": file_hash(RULE_PATH),
        "test_quarters": SPLITS["test"],
        "rows_scored": int(len(scored)),
        "rows_with_outcome": int(scored["label"].notna().sum()),
    }
    RECORD.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
