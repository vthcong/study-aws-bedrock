"""Offline tests: no AWS calls.  Run:  /opt/miniconda3/envs/AI/bin/python -m pytest -v"""
import io
import json

import rag


class FakeClient:
    """Stands in for bedrock-runtime. The vector says whether the text mentions refunds."""

    def __init__(self, reply=""):
        self.reply, self.embedded = reply, []

    def invoke_model(self, modelId, body):
        text = json.loads(body)["inputText"]
        self.embedded.append(text)
        vector = [1.0, 0.0] if "refund" in text.lower() else [0.0, 1.0]
        result = {"embedding": vector, "inputTextTokenCount": len(text.split())}
        return {"body": io.BytesIO(json.dumps(result).encode())}

    def converse(self, **request):
        return {"output": {"message": {"content": [{"text": self.reply}]}},
                "usage": {"inputTokens": 10, "outputTokens": 5}}


CHUNKS = [{"source": "a.md", "heading": "Storage", "text": "200 GB"},
          {"source": "a.md", "heading": "Refunds", "text": "14 days"}]


def test_heading_path_follows_the_levels():
    text = "# Book\n## Plan\n### Refunds\n14 days\n## Support\nemail"
    assert rag.split_sections(text) == [("Book > Plan > Refunds", "14 days"), ("Book > Support", "email")]


def test_comment_in_code_block_is_not_a_heading():
    sections = rag.split_sections("# Title\n```\n# a comment\nx = 1\n```")
    assert sections == [("Title", "```\n# a comment\nx = 1\n```")]


def test_long_text_is_cut_without_losing_words():
    body = "one two three\nfour five\n" + " ".join(str(n) for n in range(12))
    pieces = rag.split_long(body, max_words=5)
    assert all(len(piece.split()) <= 5 for piece in pieces)
    assert " ".join(pieces).split() == body.split()


def test_notebook_outputs_and_hidden_folders_are_skipped(tmp_path):
    cell = {"cell_type": "code", "source": ["x = 1"], "outputs": [{"text": ["SECRET-OUTPUT"]}]}
    (tmp_path / "n.ipynb").write_text(json.dumps({"cells": [cell]}))
    (tmp_path / ".hidden").mkdir()
    (tmp_path / ".hidden" / "h.md").write_text("SECRET-HIDDEN")
    (tmp_path / "keys.csv").write_text("SECRET-CSV")
    chunks = rag.load_chunks(tmp_path)
    assert [c["source"] for c in chunks] == ["n.ipynb"]
    assert "SECRET" not in chunks[0]["text"]


def test_index_embeds_only_changed_chunks(tmp_path):
    path = tmp_path / "x.index.json"
    rag.build_index(FakeClient(), CHUNKS, rag.Meter(), path)
    client = FakeClient()
    changed = [CHUNKS[0], {**CHUNKS[1], "text": "30 days"}]
    rag.build_index(client, changed, rag.Meter(), path)
    assert len(client.embedded) == 1 and "30 days" in client.embedded[0]
    assert len(json.loads(path.read_text())["vectors"]) == 2  # the old vector is gone


def test_answer_maps_citations_to_chunks_and_flags_invented_ones():
    client = FakeClient("Within 14 days [1]. Also free [7].")
    index = rag.build_index(client, CHUNKS, rag.Meter())
    result = rag.answer(client, index, "refund?", rag.Meter())
    assert result["cited"][1]["heading"] == "Refunds"
    assert result["bad_citations"] == [7]


def test_citation_forms():
    assert rag.cited_numbers("a [1][3]. b [2, 4]. c [x] d [2026-12-06]") == [1, 2, 3, 4]


def test_first_question_is_not_rewritten():
    meter = rag.Meter()
    assert rag.standalone_question(FakeClient("other"), [], "How much?", meter) == "How much?"
    assert meter.input_tokens == 0


def test_refusal_with_citations_becomes_a_plain_refusal():
    client = FakeClient("I don't know. [1], [2]")
    index = rag.build_index(client, CHUNKS, rag.Meter())
    result = rag.answer(client, index, "refund?", rag.Meter())
    assert result["text"] == rag.UNKNOWN and result["cited"] == {}


def test_quote_is_removed_from_the_answer_and_checked():
    client = FakeClient("<quote>14 Days.</quote>\nWithin 14 days [1].")
    index = rag.build_index(client, CHUNKS, rag.Meter())
    result = rag.answer(client, index, "refund?", rag.Meter())
    assert result["text"] == "Within 14 days [1]." and result["quote_found"]
    assert not rag.in_sources("365 days", result["found"])
    assert rag.in_sources("a cachePoint marks it", [(1.0, {**CHUNKS[0], "text": "A **`cachePoint`** marks it."})])
