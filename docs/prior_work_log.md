# Prior-work / originality log

Checked 2026-11-30, by searching Kaggle directly (not just via Google) and by a separate
general web search. Screenshots of each search are kept outside the repo (sent to me, not
committed, since they're evidence for the viva rather than project source material).

| # | Link | What it is | How mine differs |
|---|---|---|---|
| 1 | https://www.kaggle.com/datasets/udayr007/national-credit-union-administrationncua | A 3-year-old raw mirror of 2022 NCUA quarterly text files. Code tab: 0 notebooks. 2 upvotes, 91 downloads total. | No modelling exists on it at all — it's a raw copy of public data, not prior art for a solution. |
| 2 | https://www.kaggle.com/datasets/tensorust/ncua-cu-distress-sample | A commercial teaser (25-row free sample) for a paid "distress flag" scorecard on the June 2026 filing, sold by Tensorust LLC. Code (0), 0 upvotes. | Not a trained model — a hand-written rule (net worth under 7%, delinquency up, charge-offs up, losing money). I'm defining my own target from my own EDA rather than reusing this exact flag combination, specifically to keep clear water from their product. |
| 3 | Peng, Q., McKillop, D., Quinn, B. and Liu, K. (2025) 'Modeling and predicting failure in US credit unions', *International Journal of Forecasting*, 41(3), pp.1237-1259. https://doi.org/10.1016/j.ijforecast.2024.12.004 | A random forest model predicting US credit union liquidation one year ahead, using 44 factors from (almost certainly) this same NCUA data; 97.9% test accuracy on the full feature set, compared against 7 other classifiers. No code or dataset published alongside it. | Different target: near-term asset-quality deterioration (delinquency rise / net-worth drop over the next 1-2 quarters), not terminal liquidation. This is an earlier-warning signal, avoids reproducing published results, and sidesteps the extreme class imbalance of true liquidation (a very rare event). Explicitly cited and differentiated in the report's Introduction, not hidden. |

No GitHub repository was found training a classifier on this data either — the one related repo,
`bnovarini/ncua-data-analysis`, is a data-cleaning/ETL pipeline with no model, no classifier, and
no notebooks (confirmed by reading its README directly). Google's own AI Overview, when searched
for `"NCUA call report" classification model github machine learning`, states: "There is no widely
known public GitHub repository specifically dedicated to a turnkey 'NCUA call report
classification model.'"
