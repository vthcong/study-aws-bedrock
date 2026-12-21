"""Offline tests: no AWS calls.  Run:  /opt/miniconda3/envs/AI/bin/python -m pytest -v"""
import json

from chatbot import ThinkingFilter, read_stream, save_chat, trim
from tools import run_tool


def delta(index, **content):
    return {"contentBlockDelta": {"contentBlockIndex": index, "delta": content}}


def tool_events(stop_reason, *pieces):
    start = {"contentBlockIndex": 1, "start": {"toolUse": {"toolUseId": "t1", "name": "get_time"}}}
    return ([delta(0, text="<thinking>use a tool</thinking>"), {"contentBlockStart": start}]
            + [delta(1, toolUse={"input": piece}) for piece in pieces]
            + [{"messageStop": {"stopReason": stop_reason}}])


def test_thinking_hidden_for_any_chunk_size():
    text = "<thinking>secret</thinking>Hello <b> world"
    for size in range(1, len(text) + 1):
        f = ThinkingFilter()
        shown = "".join(f.feed(text[i:i + size]) for i in range(0, len(text), size)) + f.flush()
        assert shown == "Hello <b> world", f"chunk size {size}"


def test_tool_input_is_joined_then_parsed():
    message, stop, _ = read_stream(tool_events("tool_use", '{"timez', 'one": "Asia/Tokyo"}'), lambda _: None)
    assert stop == "tool_use"
    assert message["content"][1]["toolUse"]["input"] == {"timezone": "Asia/Tokyo"}


def test_cut_off_tool_request_is_dropped():
    message, _, _ = read_stream(tool_events("max_tokens", '{"timez'), lambda _: None)
    assert not any("toolUse" in block for block in message["content"])


def test_unknown_tool_returns_error_result():
    result = run_tool({"toolUseId": "t1", "name": "delete_everything", "input": {}})
    assert result["toolResult"]["status"] == "error"


def test_days_between_counts_a_leap_day():
    request = {"toolUseId": "t1", "name": "days_between",
               "input": {"start_date": "2028-02-28", "end_date": "2028-03-01"}}
    assert run_tool(request)["toolResult"]["content"] == [{"json": {"days": 2}}]


def message(role, **block):
    return {"role": role, "content": [block]}


def test_trim_keeps_tool_request_and_result_together():
    old = [message("user", text="hi"), message("assistant", text="hello")]
    tool_turn = [message("user", text="time?"), message("assistant", toolUse={}),
                 message("user", toolResult={}), message("assistant", text="noon")]
    new = [message("user", text="thanks")]
    assert trim(old + tool_turn + new, 2) == tool_turn + new
    assert trim(old + tool_turn + new, 1) == new
    assert trim(old, 5) == old


def test_save_chat_writes_the_conversation(tmp_path):
    history = [message("user", text="Xin chào")]
    path = save_chat(history, "Be brief.", tmp_path)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["messages"] == history
    assert saved["system"] == "Be brief."
