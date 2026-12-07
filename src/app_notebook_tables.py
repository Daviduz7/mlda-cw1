"""Copy three tables out of the SAVED OUTPUT of notebooks/07_modelling.ipynb.

Why: the tuning and validation numbers of the three models were only printed in
that notebook, never saved as files. This script reads the printed text and
writes it to small CSVs for the app. Nothing is typed by hand and no model is
re-run. Run from the repo root:  python -m src.app_notebook_tables
"""

import ast
import json
import re

import pandas as pd

from src.data_download import PROJECT_ROOT

NOTEBOOK = PROJECT_ROOT / "notebooks" / "07_modelling.ipynb"
OUT = PROJECT_ROOT / "app" / "data"


def cell_text(cell_id: str) -> str:
    """The printed (stdout) text of one code cell."""
    notebook = json.load(open(NOTEBOOK))
    cell = next(c for c in notebook["cells"] if c["id"] == cell_id)
    return "".join("".join(o["text"]) for o in cell["outputs"] if o.get("name") == "stdout")


def tuning_tables() -> pd.DataFrame:
    """Cell c04: the five best settings of each model (one row per setting)."""
    lines = cell_text("c04").splitlines()
    parts = []
    for i, line in enumerate(lines):
        match = re.match(r"=== (.+): five best of (\d+)", line)
        if not match:
            continue
        model, tried = match.group(1), int(match.group(2))
        header = lines[i + 1].split()
        for rank in range(1, 6):
            values = lines[i + 1 + rank].split()
            assert len(values) == len(header), (model, values)
            row = dict(zip(header, values))
            # pandas printed a missing value for "None" (the default), so say None
            settings = "; ".join(f"{k}={row[k]}" for k in header[:-3]).replace("=NaN", "=None")
            parts.append({"model": model, "settings_tried": tried, "rank": rank, "settings": settings,
                          "cv_ap": float(row["cv_ap"]), "cv_ap_std": float(row["cv_ap_std"]),
                          "fit_ap": float(row["fit_ap"])})
        chosen = ast.literal_eval(re.search(r"Chosen: (\{.*\})", "\n".join(lines[i:])).group(1))
        parts[-5]["chosen_setting"] = str(chosen)
    return pd.DataFrame(parts)


def fold_tables() -> pd.DataFrame:
    """Cell c07: average precision and precision by validation fold, with persistence."""
    lines = cell_text("c07").splitlines()
    out = []
    for i, line in enumerate(lines):
        if line.startswith("Average precision by fold") or line.startswith("Precision (%) at the same"):
            metric = "average precision" if line.startswith("Average") else "precision % at persistence alert count"
            header = re.split(r"\s{2,}", lines[i + 1].strip())
            for row in lines[i + 2:i + 6]:
                quarter, *values = row.split()
                for name, value in zip(header, values):
                    out.append({"metric": metric, "fold": quarter, "forecaster": name, "value": float(value)})
    return pd.DataFrame(out)


def validation_table() -> pd.DataFrame:
    """Cell c09: validation results of every forecaster on the same rows."""
    lines = cell_text("c09").splitlines()
    header = lines[1].split()
    rows = []
    for line in lines[2:]:
        name = re.match(r"(\D+?)\s{2,}", line).group(1)
        rows.append([name] + [float(v) for v in line[len(name):].split()])
    return pd.DataFrame(rows, columns=["forecaster"] + header)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    tuning_tables().to_csv(OUT / "models_tuning.csv", index=False)
    fold_tables().to_csv(OUT / "models_folds.csv", index=False)
    validation_table().to_csv(OUT / "models_validation.csv", index=False)
    print("Wrote models_tuning.csv, models_folds.csv, models_validation.csv to app/data/")
