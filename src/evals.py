"""Week 5: a small evaluation harness. It knows nothing about AWS or about what is being tested.

A *case* is a dict: {"id", "kind", "question", ...}. You give run_suite two functions:
    run_one(case) -> output (a dict that has at least "text")
    grade(case, output) -> {"check name": True or False, ...}
A case passes when every check passes. Results can be saved, loaded and compared.
"""
import json
import math
import re
import time
from pathlib import Path


def load_cases(path):
    """Read cases from a JSON file and refuse a set with a missing or repeated id."""
    cases = json.loads(Path(path).read_text(encoding="utf-8"))
    seen = set()
    for case in cases:
        for key in ("id", "kind", "question"):
            if not case.get(key):
                raise ValueError(f"A case needs '{key}': {case}")
        if case["id"] in seen:
            raise ValueError(f"The id '{case['id']}' is used twice")
        seen.add(case["id"])
    return cases


def matches_all(text, patterns):
    """True when every regular expression is found in the text (case does not matter)."""
    return all(re.search(p, text, flags=re.I) for p in patterns)


def matches_none(text, patterns):
    return not any(re.search(p, text, flags=re.I) for p in patterns)


def run_suite(cases, run_one, grade, repeats=1):
    """Run every case `repeats` times. A crash in one run counts as a failure of that run."""
    results = []
    for case in cases:
        runs = []
        for _ in range(repeats):
            start = time.time()
            try:
                output = run_one(case)
                checks, error = grade(case, output), None
                text = str(output.get("text", ""))[:300]
            except Exception as problem:  # one broken case must not stop the whole suite
                checks, error, text = {"ran without error": False}, f"{type(problem).__name__}: {problem}", ""
            runs.append({"checks": checks, "passed": bool(checks) and all(checks.values()),
                         "seconds": round(time.time() - start, 2), "text": text, "error": error})
        results.append({"id": case["id"], "kind": case["kind"], "runs": runs})
    return results


def case_passed(result):
    """A case passes only when all of its runs pass."""
    return all(run["passed"] for run in result["runs"])


def is_flaky(result):
    return 0 < sum(run["passed"] for run in result["runs"]) < len(result["runs"])


def wilson(passed, total, z=1.96):
    """95 percent range for a pass rate measured on `total` runs. It shows how little a small set tells you."""
    if total == 0:
        return 0.0, 1.0
    p = passed / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return max(0.0, centre - half), min(1.0, centre + half)


def summarise(results):
    """Counts of runs and cases, grouped by kind and by check name."""
    runs = [(r["kind"], run) for r in results for run in r["runs"]]
    by_kind, by_check = {}, {}
    for kind, run in runs:
        entry = by_kind.setdefault(kind, [0, 0])
        entry[0] += run["passed"]
        entry[1] += 1
        for name, ok in run["checks"].items():
            entry = by_check.setdefault(name, [0, 0])
            entry[0] += bool(ok)
            entry[1] += 1
    passed = sum(run["passed"] for _, run in runs)
    return {"runs": len(runs), "passed_runs": passed,
            "cases": len(results), "passed_cases": sum(case_passed(r) for r in results),
            "flaky": [r["id"] for r in results if is_flaky(r)],
            "failed": [r["id"] for r in results if not case_passed(r)],
            "by_kind": by_kind, "by_check": by_check,
            "seconds": round(sum(run["seconds"] for _, run in runs), 1)}


def compare(old, new):
    """Which cases got fixed, which broke, and which still fail. Cases only in one run are listed apart."""
    before = {r["id"]: case_passed(r) for r in old}
    after = {r["id"]: case_passed(r) for r in new}
    shared = [i for i in after if i in before]
    return {"fixed": [i for i in shared if after[i] and not before[i]],
            "broken": [i for i in shared if before[i] and not after[i]],
            "still_failing": [i for i in shared if not before[i] and not after[i]],
            "only_in_old": [i for i in before if i not in after],
            "only_in_new": [i for i in after if i not in before]}


def save_results(path, results, meta):
    """Write results and a description of the run (model, prompt version, cost ...)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"meta": meta, "results": results}, indent=1, ensure_ascii=False), encoding="utf-8")


def load_results(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data["meta"], data["results"]
