"""
Checks on a copy of Spider before it is used for scoring.

compare()           a copy's dev.json against the official dev split (Hugging Face
                    xlangai/spider, from the Yale group): the same db_id, question and
                    gold SQL, in the same order
gold_queries_run()  every gold query runs, read-only, on the copy's databases
"""

from __future__ import annotations

from typing import Callable, Dict, List

from benchmarks.scoring import run_readonly


def _triples(rows: List[Dict]) -> List[tuple]:
    return [(r["db_id"], " ".join(r["question"].split()), " ".join(r["query"].split())) for r in rows]


def compare(copy: List[Dict], reference: List[Dict]) -> Dict:
    a, b = _triples(copy), _triples(reference)
    same = sum(x == y for x, y in zip(a, b))
    first = next(({"index": i, "copy": x, "reference": y} for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    return {"copy_questions": len(a), "reference_questions": len(b), "identical_in_order": same,
            "all_identical": len(a) == len(b) == same, "first_difference": first}


def gold_queries_run(dev: List[Dict], db_path_for: Callable[[str], str], timeout: float = 60.0) -> Dict:
    failures = []
    for i, ex in enumerate(dev):
        flag, detail = run_readonly(db_path_for(ex["db_id"]), ex["query"], timeout)
        if flag != "ok":
            failures.append({"index": i, "db_id": ex["db_id"], "status": flag, "detail": str(detail)[:200]})
    return {"gold_queries": len(dev), "failed": len(failures), "failures": failures[:20]}
