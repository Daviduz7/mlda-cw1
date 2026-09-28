# Decision log

Each row records a choice and why it was made, for reuse in the report and viva.

| ID | Decision | Alternatives considered | Justification |
|----|----------|-------------------------|---------------|
| D0.1 | Python 3.12 | 3.14 (system default) | Stable release with wheels for all scientific packages; safer for Streamlit deployment. |
| D0.2 | uv with pyproject.toml and uv.lock | pip + venv, conda | One tool gives dependency declaration and native locking; user-level install. |
| D0.3 | MIT licence | Apache 2.0 | Simple and permitted by the brief; patent clauses not needed. |
| D0.4 | Public GitHub repo | Private | Simplest deployment path; marker can open it. |
| D0.5 | Anonymous repo-local Git identity | Global identity | Coursework rule: the student's name must not appear anywhere. |
| D0.6 | Folder split: app / notebooks / src / data / models | Single flat folder | Notebook and app share code from src; keeps the repo clean. |