"""Offline tests for the evaluation harness. Run:  /opt/miniconda3/envs/AI/bin/python -m pytest -v"""
import json

import pytest

import evals

CASES = [{"id": "a", "kind": "easy", "question": "q1"},
         {"id": "b", "kind": "hard", "question": "q2"}]


def grade(case, output):
    return {"right": output["text"] == "ok", "short": len(output["text"]) < 5}


def test_load_cases_refuses_missing_and_repeated_ids(tmp_path):
    good = tmp_path / "good.json"
    good.write_text(json.dumps(CASES))
    assert [c["id"] for c in evals.load_cases(good)] == ["a", "b"]
    for bad in ([{"id": "a", "kind": "x"}], [CASES[0], CASES[0]]):
        path = tmp_path / "bad.json"
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            evals.load_cases(path)


def test_a_case_passes_only_when_every_check_passes():
    results = evals.run_suite(CASES, lambda c: {"text": "ok" if c["id"] == "a" else "no"}, grade)
    assert [evals.case_passed(r) for r in results] == [True, False]
    assert results[1]["runs"][0]["checks"] == {"right": False, "short": True}


def test_a_crash_is_a_failure_and_the_suite_goes_on():
    def run_one(case):
        if case["id"] == "a":
            raise TimeoutError("slow")
        return {"text": "ok"}

    results = evals.run_suite(CASES, run_one, grade)
    assert results[0]["runs"][0]["error"] == "TimeoutError: slow" and not results[0]["runs"][0]["passed"]
    assert evals.case_passed(results[1])


def test_repeats_and_flaky_cases():
    answers = iter(["ok", "no", "ok", "ok"])
    results = evals.run_suite(CASES, lambda c: {"text": next(answers)}, grade, repeats=2)
    summary = evals.summarise(results)
    assert summary["flaky"] == ["a"] and summary["failed"] == ["a"]
    assert summary["runs"] == 4 and summary["passed_runs"] == 3 and summary["passed_cases"] == 1
    assert summary["by_kind"] == {"easy": [1, 2], "hard": [2, 2]}


def test_compare_lists_fixed_broken_and_new():
    def result(id, ok):
        return {"id": id, "kind": "k", "runs": [{"passed": ok}]}

    old = [result("a", True), result("b", False), result("c", False), result("gone", True)]
    new = [result("a", False), result("b", True), result("c", False), result("fresh", True)]
    assert evals.compare(old, new) == {"fixed": ["b"], "broken": ["a"], "still_failing": ["c"],
                                       "only_in_old": ["gone"], "only_in_new": ["fresh"]}


def test_matches():
    assert evals.matches_all("It costs 4.99 EUR", [r"4\.99", "eur"])
    assert not evals.matches_all("It costs 5 EUR", [r"4\.99"])
    assert evals.matches_none("fine", ["secret"]) and not evals.matches_none("a Secret", ["secret"])


def test_wilson_range_is_wide_for_few_runs():
    low, high = evals.wilson(20, 24)
    assert 0.6 < low < 0.65 and 0.92 < high < 0.95
    assert evals.wilson(0, 0) == (0.0, 1.0)
    assert evals.wilson(10, 10)[1] == 1.0


def test_results_round_trip(tmp_path):
    results = evals.run_suite(CASES, lambda c: {"text": "ok"}, grade)
    evals.save_results(tmp_path / "x" / "r.json", results, {"model": "m"})
    meta, loaded = evals.load_results(tmp_path / "x" / "r.json")
    assert meta == {"model": "m"} and loaded == results
