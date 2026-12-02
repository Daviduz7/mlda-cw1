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
# Older cycles were published under another path and file name (read from NCUA's
# quarterly-data page on 2026-12-02): QCR<YYYY><MM>.zip, e.g. QCR201203.zip.
# Exceptions listed there (2013-06, 2010) are not handled: a failed download is
# reported rather than guessed around.
LEGACY_URL_TEMPLATE = "https://ncua.gov/files/publications/data-apps/QCR{year}{month}.zip"


def candidate_urls(quarter: str) -> list[str]:
    """Addresses to try, most likely first.

    The recent pattern is tried first, so every quarter that worked before still
    uses the same address.
    """
    year, month = quarter.split("-")
    return [NCUA_URL_TEMPLATE.format(quarter=quarter),
            LEGACY_URL_TEMPLATE.format(year=year, month=month)]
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
    out_dir = RAW_DIR / quarter
    # The file keeps one name whichever address it came from.
    zip_path = out_dir / f"call-report-data-{quarter}.zip"

    if not zip_path.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        # Download under a temporary name: an interrupted download must not be
        # mistaken for a complete file on the next run.
        part_path = zip_path.with_suffix(".part")
        errors = []
        for url in candidate_urls(quarter):
            print(f"Downloading {url} ...")
            try:
                urlretrieve(url, part_path)
            except OSError as error:  # includes HTTP errors such as 404
                errors.append(f"{url}: {error}")
                continue
            # A server can answer 200 with an error page, so check it is a zip.
            if zipfile.is_zipfile(part_path):
                part_path.replace(zip_path)
                break
            errors.append(f"{url}: not a zip file")
        else:
            part_path.unlink(missing_ok=True)
            if not any(out_dir.iterdir()):
                out_dir.rmdir()  # do not leave an empty folder behind
            raise RuntimeError(f"Could not download {quarter}:\n  " + "\n  ".join(errors))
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
