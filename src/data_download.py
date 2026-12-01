"""Download and extract NCUA 5300 Call Report quarterly data.

Files land in data/raw/ncua/<quarter>/ and are git-ignored (see .gitignore:
data/raw/*).

Usage (from the repo root):
    python src/data_download.py 2026-06              # one quarter
    python src/data_download.py 2023-03 2026-06      # a range, inclusive
"""

import sys
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

NCUA_URL_TEMPLATE = "https://ncua.gov/files/publications/analysis/call-report-data-{quarter}.zip"
# Anchored to the repo root, not the working directory: a notebook runs from
# notebooks/, and a relative path put raw data there, outside the .gitignore rule.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "ncua"


def quarter_range(first: str, last: str) -> list[str]:
    """Quarter-end labels from first to last inclusive, e.g. '2023-03'."""
    months = pd.period_range(first, last, freq="M")
    return [str(m) for m in months if m.month % 3 == 0]


def download_quarter(quarter: str, list_files: bool = True) -> Path:
    """Download and extract one quarter, e.g. quarter='2026-06'."""
    url = NCUA_URL_TEMPLATE.format(quarter=quarter)
    out_dir = RAW_DIR / quarter
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / f"call-report-data-{quarter}.zip"

    if not zip_path.exists():
        print(f"Downloading {url} ...")
        # Download under a temporary name: an interrupted download must not be
        # mistaken for a complete file on the next run.
        part_path = zip_path.with_suffix(".part")
        urlretrieve(url, part_path)
        part_path.replace(zip_path)
    else:
        print(f"Already downloaded: {zip_path.relative_to(PROJECT_ROOT)}")

    print(f"Extracting to {out_dir.relative_to(PROJECT_ROOT)} ...")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(out_dir)

    if list_files:
        print("\nFiles found:")
        for p in sorted(out_dir.iterdir()):
            if p != zip_path:
                size_kb = p.stat().st_size / 1024
                print(f"  {p.name:40s} {size_kb:10.1f} KB")

    return out_dir


if __name__ == "__main__":
    args = sys.argv[1:] or ["2026-06"]
    for q in quarter_range(args[0], args[-1]):
        download_quarter(q, list_files=len(args) == 1)
