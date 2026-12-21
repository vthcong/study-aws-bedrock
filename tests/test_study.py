"""Offline tests for study.py: no AWS calls.  Run:  /opt/miniconda3/envs/AI/bin/python -m pytest -v"""
import json
import os
from types import SimpleNamespace

import pytest

pytest.importorskip("strands")
import study  # noqa: E402


def price_data():
    def product(model, kind, feature="On-demand Inference"):
        return {"attributes": {"model": model, "inferenceType": kind, "feature": feature}}

    def term(usd):
        return {"t": {"priceDimensions": {"d": {"unit": "1K tokens", "pricePerUnit": {"USD": usd}}}}}

    return {"products": {"a": product("Nova Lite", "Input tokens"), "b": product("Nova Lite", "Output tokens"),
                         "c": product("Nova Lite", "Input tokens", "Batch Inference"),
                         "f": {"attributes": {"inferenceType": "Input tokens", "feature": "On-demand Inference"}},
                         "d": product("Nova 2.0 Lite", "Input tokens"), "e": product("Nova 2.0 Lite", "Output tokens")},
            "terms": {"OnDemand": {"a": term("0.000065"), "b": term("0.00026"), "c": term("0.0000325"),
                                   "d": term("0.000363"), "e": term("0.002992")}}}


TABLE = study.price_table(price_data())


def test_only_standard_on_demand_prices_per_million():
    assert TABLE["Nova Lite"] == {"input": 0.065, "output": 0.26}


def test_model_names_match_exactly_apart_from_spelling():
    assert study.find_model(TABLE, "amazon nova-lite") == "Nova Lite"
    with pytest.raises(ValueError, match="Nova 2.0 Lite"):
        study.find_model(TABLE, "Nova")  # ambiguous: never pick one


def test_cost_is_calculated_in_code():
    assert study.estimate(TABLE, "Nova Lite", 10_000, 2_000, 300)["usd_total"] == 2.08
    with pytest.raises(ValueError):
        study.estimate(TABLE, "Nova Lite", -1, 1, 1)


def test_price_cache_is_reused_and_survives_a_failed_download(tmp_path):
    cache, calls = tmp_path / "p.json", []

    def fetch(url):
        calls.append(url)
        return json.dumps(price_data())

    def broken(url):
        raise OSError("offline")

    study.load_prices(cache, fetch)
    study.load_prices(cache, fetch)
    assert len(calls) == 1
    os.utime(cache, (0, 0))  # make the copy old
    assert study.load_prices(cache, broken)["products"]
    with pytest.raises(ValueError, match="could not be downloaded"):
        study.load_prices(tmp_path / "none.json", broken)


def test_note_stays_in_its_folder_and_is_never_overwritten(tmp_path):
    folder = tmp_path / "notes"
    path = study.save_note(folder, "../../.env", "x")
    assert path.parent == folder and path.name == "env.md"
    with pytest.raises(ValueError, match="already exists"):
        study.save_note(folder, "env", "y")
    assert "x" in path.read_text()


def test_note_needs_content_and_has_a_size_limit(tmp_path):
    for title, text in (("!!!", "x"), ("a", "  "), ("a", "x" * (study.MAX_NOTE + 1))):
        with pytest.raises(ValueError):
            study.save_note(tmp_path, title, text)


def test_note_chunks_take_lesson_text_only(tmp_path):
    cells = [{"cell_type": "markdown", "source": ["# Title\n", "lesson text"]},
             {"cell_type": "code", "source": ["SECRET_CODE = 1"], "outputs": []}]
    for folder in ("lessons/W1", "lessons/playground", "lessons/W3/docs", "notes"):
        (tmp_path / folder).mkdir(parents=True)
    (tmp_path / "lessons/W1/a.ipynb").write_text(json.dumps({"cells": cells}))
    (tmp_path / "lessons/playground/p.ipynb").write_text(json.dumps({"cells": cells}))
    (tmp_path / "lessons/W3/docs/h.md").write_text("# Sample\nnot my notes")
    (tmp_path / "notes/n.md").write_text("# Mine\nmy note")
    chunks = study.note_chunks(tmp_path)
    assert sorted(c["source"] for c in chunks) == ["lessons/W1/a.ipynb", "notes/n.md"]
    assert "SECRET" not in str(chunks)


def test_saving_needs_approval_and_reading_does_not():
    def cancelled(name, answer):
        event = SimpleNamespace(tool_use={"name": name, "input": {}}, cancel_tool=False)
        study.approval_hook(lambda n, a: answer)(event)
        return bool(event.cancel_tool)

    assert cancelled("save_note", False) and not cancelled("save_note", True)
    assert not cancelled("search_notes", False)


def test_unknown_model_says_there_is_no_price():
    with pytest.raises(ValueError, match="there is no price"):
        study.price({"Nova Lite": {"input": 1, "output": 2}}, "Claude Opus")


def test_reply_shows_file_names_not_markup():
    class Result:
        stop_reason = "end_turn"

        def __str__(self):
            return 'A step limit. <file_reference file="lessons/a.ipynb" />'

    text, _ = study.reply(lambda question, limits: Result(), "why?")
    assert text == "A step limit. lessons/a.ipynb"
