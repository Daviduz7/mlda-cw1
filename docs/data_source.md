# Data source

| Item | Value |
|---|---|
| Dataset | NCUA 5300 Call Report — quarterly financial data for US federally insured credit unions |
| Publisher | National Credit Union Administration (NCUA), U.S. federal government |
| Source page | https://ncua.gov/analysis/credit-union-corporate-call-report-data/quarterly-data |
| Download pattern | One ZIP per quarter, e.g. `https://ncua.gov/files/publications/analysis/call-report-data-2026-06.zip`. Quarterly files are published from 1994 Q1 through 2026 Q2 (latest at time of writing). |
| Licence | U.S. federal government work (public domain) |
| Format | Comma-delimited text files inside each ZIP, as several linked tables (FOICU institution profile, FS220-series financial-statement schedules, AcctDesc account-description dictionary), joined on charter number + cycle date |
| Data dictionary | No single XLSX like SBA's — field meanings come from NCUA's "Call Report Forms & Instructions Archive" (linked from the source page) plus the AcctDesc table included in every quarterly extract |
| Quarters used | To be fixed in Stage 2, once we settle how many trailing quarters the deterioration panel needs |
| Downloaded | One quarter so far: 2026-06, with `src/data_download.py` into `data/raw/ncua/2026-06/` (git-ignored) |

## Why this replaced the SBA dataset

The SBA 7(a) FOIA dataset was dropped after the lecturer confirmed (by email) that Kaggle-origin
data is barred even when re-downloaded from the original publisher, and an older SBA extract is
one of the most heavily analysed public ML datasets online. See `docs/decision_log.md` (D1.1-D1.2)
and `docs/prior_work_log.md` for the full originality check on the replacement dataset.
