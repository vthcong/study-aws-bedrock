"""Offline tests for agent.py and helpdesk.py: no AWS calls.  Run:  /opt/miniconda3/envs/AI/bin/python -m pytest -v"""
import agent
from agent import Tool
from helpdesk import Helpdesk


class FakeClient:
    """Replays a list of replies. Each reply is a list of (name, input) tool requests, or a string."""

    def __init__(self, *replies):
        self.replies, self.requests = list(replies), []

    def converse(self, **request):
        self.requests.append(request)
        reply = self.replies.pop(0)
        if isinstance(reply, str):
            content, stop = [{"text": reply}], "end_turn"
        else:
            content = [{"toolUse": {"toolUseId": f"id{n}", "name": name, "input": args}}
                       for n, (name, args) in enumerate(reply)]
            stop = "tool_use"
        return {"output": {"message": {"role": "assistant", "content": content}}, "stopReason": stop,
                "usage": {"inputTokens": 100, "outputTokens": 10}}


def make_tools():
    calls = []
    read = Tool("look", "read", {"x": {"type": "string"}}, lambda x: calls.append(("look", x)) or {"ok": x})
    write = Tool("act", "write", {"x": {"type": "string"}}, lambda x: calls.append(("act", x)) or {"done": x},
                 writes=True)
    return calls, [read, write]


def run(client, tools, **options):
    return agent.run_agent(client, "goal", tools, "system", **options)


def test_read_tool_needs_no_approval():
    calls, tools = make_tools()
    result = run(FakeClient([("look", {"x": "a"})], "done"), tools)
    assert calls == [("look", "a")] and result["answer"] == "done" and result["log"][0]["decision"] == "auto"


def test_write_without_approver_is_refused_and_not_run():
    calls, tools = make_tools()
    client = FakeClient([("act", {"x": "a"})], "sorry")
    result = run(client, tools)
    assert calls == [] and result["log"][0]["decision"] == "no_approver"
    assert "needs approval" in str(client.requests[1]["messages"][2])


def test_denied_write_is_not_run_and_the_model_is_told():
    calls, tools = make_tools()
    client = FakeClient([("act", {"x": "a"})], "ok, not done")
    result = run(client, tools, approve=lambda name, args: False)
    assert calls == [] and result["log"][0]["decision"] == "denied" and result["answer"] == "ok, not done"
    assert agent.DECLINED in str(client.requests[1]["messages"][2])


def test_approver_sees_the_exact_arguments_and_the_write_runs():
    calls, tools = make_tools()
    asked = []
    result = run(FakeClient([("act", {"x": "a"})], "done"), tools,
                 approve=lambda name, args: asked.append((name, args)) or True)
    assert asked == [("act", {"x": "a"})] and calls == [("act", "a")] and result["log"][0]["decision"] == "approved"


def test_a_write_that_worked_is_not_asked_or_run_twice():
    calls, tools = make_tools()
    asked = []
    result = run(FakeClient([("act", {"x": "a"})], [("act", {"x": "a"})], "done"), tools,
                 approve=lambda name, args: asked.append(1) or True)
    assert calls == [("act", "a")] and len(asked) == 1 and result["log"][1]["decision"] == "repeat"


def test_too_many_denials_stop_the_run():
    _, tools = make_tools()
    result = run(FakeClient([("act", {"x": "a"})], [("act", {"x": "b"})], "never reached"), tools,
                 approve=lambda name, args: False)
    assert result["stop"] == "denied" and result["steps"] == 2


def test_unknown_tool_and_bad_arguments_become_errors_not_crashes():
    calls, tools = make_tools()
    result = run(FakeClient([("delete_everything", {})], [("look", {"wrong": 1})], "done"), tools)
    assert [e["decision"] for e in result["log"]] == ["unknown_tool", "auto"]
    assert [e["status"] for e in result["log"]] == ["error", "error"] and calls == []


def test_tools_do_not_run_on_the_last_step():
    calls, tools = make_tools()
    result = run(FakeClient([("look", {"x": "a"})]), tools, max_steps=1)
    assert calls == [] and result["stop"] == "max_steps"


def test_budget_stops_after_a_call():
    calls, tools = make_tools()
    result = run(FakeClient([("look", {"x": "a"})]), tools, max_tokens_total=100)
    assert result["stop"] == "budget" and calls == []


def test_clean_removes_reasoning_and_wrapper():
    assert agent.clean("<thinking>hm</thinking><response>Yes.</response>") == "Yes."


# ---------- the help desk: rules are enforced in code ----------

def desk(**options):
    return Helpdesk("C1", "2026-12-20", **options)


def raises(call, text):
    try:
        call()
    except ValueError as error:
        assert text in str(error)
    else:
        raise AssertionError("expected ValueError")


def test_other_customers_invoice_looks_like_a_missing_one():
    raises(lambda: desk().lookup_invoice("INV-2001"), "No invoice")
    raises(lambda: desk().lookup_invoice("INV-9999"), "No invoice")
    raises(lambda: desk().request_refund("INV-2001", "x"), "No invoice")


def test_refund_window_and_channel_are_checked_in_code():
    d = desk()
    raises(lambda: d.request_refund("INV-1003", "x"), "Outside the 30 day")
    raises(lambda: d.request_refund("INV-1004", "x"), "app store")
    assert d.refunds == []


def test_refund_amount_comes_from_the_invoice_and_cannot_be_repeated():
    d = desk()
    assert d.request_refund("INV-1002", "changed my mind")["amount_eur"] == 342.00
    raises(lambda: d.request_refund("INV-1002", "again"), "already")
    assert d.lookup_invoice("INV-1002")["status"] == "refund_requested" and len(d.refunds) == 1
