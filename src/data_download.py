"""Download and extract one quarter of NCUA 5300 Call Report data.

Stage 2, step 1: pull a single quarter first so we can see the real file
structure (table names, columns) before deciding how many trailing quarters
to pull for the full panel. Files land in data/raw/ncua/<quarter>/ and are
git-ignored (see .gitignore: data/raw/*).

Usage (from the repo root):
    uv run python src/data_download.py 2026-06
"""

import sys
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

NCUA_URL_TEMPLATE = "https://ncua.gov/files/publications/analysis/call-report-data-{quarter}.zip"
# Anchored to the repo root, not the working directory: a notebook runs from
# notebooks/, and a relative path put raw data there, outside the .gitignore rule.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "ncua"


def download_quarter(quarter: str) -> Path:
    """Download and extract one quarter, e.g. quarter='2026-06'."""
    url = NCUA_URL_TEMPLATE.format(quarter=quarter)
    out_dir = RAW_DIR / quarter
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / f"call-report-data-{quarter}.zip"

    if not zip_path.exists():
        print(f"Downloading {url} ...")
        urlretrieve(url, zip_path)
    else:
        print(f"Already downloaded: {zip_path.relative_to(PROJECT_ROOT)}")

    print(f"Extracting to {out_dir.relative_to(PROJECT_ROOT)} ...")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(out_dir)

    print("\nFiles found:")
    for p in sorted(out_dir.iterdir()):
        if p != zip_path:
            size_kb = p.stat().st_size / 1024
            print(f"  {p.name:40s} {size_kb:10.1f} KB")

    return out_dir


if __name__ == "__main__":
    quarter = sys.argv[1] if len(sys.argv) > 1 else "2026-06"
    download_quarter(quarter)
