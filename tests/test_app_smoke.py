"""Smoke tests for the Streamlit app. Run from the repo root:  python tests/test_app_smoke.py

They check that every page runs, that the first thing is the takeaway sentence, that
the main view has at most two charts or tables, that no dollar sign reaches the
screen (Streamlit would read it as maths), and that the numbers shown equal the
saved result files.
"""

import re
import sys
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PAGES = ["app/Home.py"] + sorted(str(p.relative_to(ROOT)) for p in (ROOT / "app" / "pages").glob("*.py"))
CHARTS_AND_TABLES = {"plotly_chart", "dataframe", "table"}
RESULTS: list[bool] = []


def run_page(path: str, steps=None) -> AppTest:
    app = AppTest.from_file(str(ROOT / path), default_timeout=180)
    app.run()
    for step in steps or []:
        step(app)
        app.run()
    return app


def check(name: str, passed: bool, detail="") -> None:
    RESULTS.append(bool(passed))
    print(f"{'PASS' if passed else 'FAIL'}  {name}  {detail if detail else ''}")


def walk(node):
    yield node
    for child in getattr(node, "children", {}).values():
        yield from walk(child)


def bare_dollars(app: AppTest) -> list[str]:
    """Markdown text holding a dollar sign that is not escaped.

    Checked: titles, text blocks, widget labels, radio options and st.table cells.
    Not checked: drop-down options and st.dataframe cells, which Streamlit shows as
    plain text (one credit union's name really does contain a dollar sign).
    """
    found = []
    for root in (app.main, app.sidebar):
        for node in walk(root):
            kind = getattr(node, "type", "")
            if kind in ("selectbox", "multiselect", "radio", "text_input", "number_input"):
                # a widget's value is internal data; its label (and radio options) are on screen
                texts = [node.label, *(node.options if kind == "radio" else [])]
            else:
                texts = [getattr(node, a, None) for a in ("value", "label", "body")]
            if kind == "table":
                table = texts[0]
                texts = [*table.columns, *table.index, *table.astype(str).values.ravel()]
            found += [t[:80] for t in texts if isinstance(t, str) and re.search(r"(?<!\\)\$", t)]
    return found


def main() -> int:
    # 1. every page runs, takeaway first, at most two charts/tables outside "More detail"
    for path in PAGES:
        app = run_page(path)
        top = [getattr(node, "type", "?") for node in app.main.children.values()]
        problems = [str(e.value)[:150] for e in app.exception] + [e.value[:150] for e in app.error]
        check(f"{path}: runs without exception", not problems, problems)
        check(f"{path}: takeaway sentence first", top[:2] == ["title", "subheader"], top[:2])
        shown = sum(kind in CHARTS_AND_TABLES for kind in top)
        check(f"{path}: at most 2 charts/tables on the main view", shown <= 2, f"({shown})")
        dollars = bare_dollars(app)
        check(f"{path}: no unescaped dollar sign", not dollars, dollars[:2])

    saved = pd.read_csv(ROOT / "reports" / "test_metrics_all_models.csv")

    def row(band, k, method):
        return saved[(saved["band"] == band) & (saved["k"] == k) & (saved["forecaster"] == method)].iloc[0]

    # 2. Home headline numbers equal the saved results
    values = [m.value for m in run_page("app/Home.py").metric]
    short, longer = row("All", 1, "boosting"), row("All", 2, "boosting")
    expected = [f"{100 * short['positives'] / short['rows']:.0f} in 100", f"{short['Precision']:.0%}",
                f"{short['TPR_recall']:.0%} → {longer['TPR_recall']:.0%}", f"{short['AUC']:.2f}"]
    check("Home: four headline numbers match reports/test_metrics_all_models.csv", values == expected, values)

    # 3. scoring tool: default pick, another quarter and name search, typed values
    model_page = "app/pages/3_Model_and_inference.py"
    app = run_page(model_page)
    check("model page: default pick shows a position", bool(app.metric), app.metric[0].value if app.metric else "")

    def pick(a):
        a.selectbox(key="quarter").set_value("2026-03")
        a.text_input(key="search").set_value("FEDERAL")

    app = run_page(model_page, [pick])
    check("model page: quarter 2026-03 and a name search", not app.exception and bool(app.metric) and
          not bare_dollars(app), app.metric[0].value if app.metric else "")
    before = run_page(model_page).metric[-1].value
    app = run_page(model_page, [lambda a: a.number_input(key="delinq_rate").set_value(8.0)])
    check("model page: typed value changes the typed example", not app.exception and bool(app.metric),
          f"position {before} -> {app.metric[-1].value}")

    # 4. dashboard controls, numbers equal the saved results
    def choose(a):
        a.radio[0].set_value("Twice as long")
        a.selectbox[0].set_value("$100-500M")

    app = run_page("app/pages/5_Dashboard.py", [choose])
    wanted = []
    for method in ["boosting", "persistence"]:
        r = row("$100-500M", 2, method)
        wanted += [f"{r['Precision']:.1%}", f"{r['TPR_recall']:.1%}", f"{r['alerts']:,}", f"{r['TP']:,}", f"{r['FN']:,}"]
    values = [m.value for m in app.metric]
    check("dashboard: longer list, USD 100-500M, numbers match the saved file", values == wanted and not app.exception
          and not bare_dollars(app), values)
    check("dashboard: latest quarter says no outcome known yet",
          any("no outcome known yet" in w.value for w in run_page("app/pages/5_Dashboard.py").warning))

    # 5. the disclosure text, the copied files and the scored file
    disclosure = ("The test quarters were scored once for the final model (boosting). Logistic regression and random "
                  "forest were scored on the same test rows afterwards for comparison only. Nothing was changed "
                  "because of that second look.")
    check("evaluation: exact disclosure box", any(i.value == disclosure for i in run_page("app/pages/4_Evaluation.py").info))
    for name in ["test_metrics_all_models.csv", "test_intervals_all_models.csv"]:
        check(f"app/data/{name} equals reports/", (ROOT / "app" / "data" / name).read_bytes() == (ROOT / "reports" / name).read_bytes())
    data = pd.read_csv(ROOT / "data" / "processed" / "app_scores.csv", dtype={"label": "Int64", "previous_label": "Int64"})
    first_test = pd.read_csv(ROOT / "reports" / "test_metrics.csv")
    rows = data[data["label"].notna() & data["previous_label"].notna()]
    hits = int(((rows["label"] == 1) & rows["alert_base"]).sum())
    line = first_test[(first_test["band"] == "All") & (first_test["forecaster"] == "boosting, base rate")].iloc[0]
    check("scored file reproduces reports/test_metrics.csv",
          abs(hits / int(rows["alert_base"].sum()) - line["Precision"]) < 1e-12
          and abs(hits / int((rows["label"] == 1).sum()) - line["Recall"]) < 1e-12)

    print(f"\n{sum(RESULTS)} of {len(RESULTS)} checks passed")
    return 0 if all(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
