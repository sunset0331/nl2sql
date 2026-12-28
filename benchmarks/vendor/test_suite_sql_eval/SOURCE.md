# Vendored: test-suite-sql-eval

- **Source:** https://github.com/taoyds/test-suite-sql-eval, commit `e97acc546ecbee8fa27fa8dbf025ef61493a876c`
- **Files:** `exec_eval.py`, `parse.py`, `LICENSE` (Apache License 2.0)
- **Paper:** Zhong, Yu and Klein, *Semantic Evaluation for Text-to-SQL with Distilled Test Suites* (EMNLP 2020)

**One change:** in `exec_eval.py`, `from parse import ...` became `from .parse import ...` so the files import as a package. Nothing else is modified.

**What it decides:** two queries match when their results are the same bag of rows, with columns allowed in any order. Row order counts only when the gold query contains `ORDER BY`. By default (as in the official `evaluation.py`), `DISTINCT` is removed from both queries before comparing.

On Python 3.12 and later, a few upstream regular expressions raise `SyntaxWarning: invalid escape sequence` when first compiled. They behave as intended and are left unchanged, so the files stay identical to the official ones.
