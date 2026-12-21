"""Week 4 agent loop: tools, limits, a trace, and approval for actions that change something.

Used by the lessons in lessons/W4_agents. No AWS call is made here except through the `client` you pass in.
"""
import json
import re
import time
from dataclasses import dataclass
from typing import Callable

MODEL_ID = "eu.amazon.nova-lite-v1:0"
DECLINED = "The user declined this action. Do not try it again. Tell the user it was not done."


@dataclass
class Tool:
    name: str
    description: str
    properties: dict          # {argument: {"type": ..., "description": ...}}; all are required
    fn: Callable
    writes: bool = False      # True: it changes something, so a human must approve each call

    def spec(self):
        schema = {"type": "object", "properties": self.properties, "required": list(self.properties)}
        return {"toolSpec": {"name": self.name, "description": self.description,
                             "inputSchema": {"json": schema}}}


def clean(text):
    """Nova puts reasoning in <thinking> tags, and sometimes wraps the answer in <response>."""
    text = re.sub(r"<thinking>.*?</thinking>", "", text, flags=re.S)
    return re.sub(r"</?response>", "", text).strip()


def _result(request, status, content):
    return {"toolResult": {"toolUseId": request["toolUseId"], "status": status, "content": content}}


def _error(request, text):
    return _result(request, "error", [{"text": text}])


def run_agent(client, goal, tools, system, approve=None, model=MODEL_ID, max_steps=8,
              max_tokens_total=20_000, max_denials=2, on_event=None):
    """Loop until the model answers or a limit stops it. Returns a record of the run.

    `approve(name, arguments)` must return True for every call to a tool with writes=True.
    Without it, such tools are refused. `run["log"]` has one entry per tool request.
    """
    by_name = {tool.name: tool for tool in tools}
    messages = [{"role": "user", "content": [{"text": goal}]}]
    run = {"answer": "", "stop": "max_steps", "steps": 0, "log": [],
           "input_tokens": 0, "output_tokens": 0, "messages": messages}
    seen, done, denials = {}, set(), 0
    started = time.monotonic()

    def note(step, request, decision, status):
        entry = {"step": step, "tool": request["name"], "input": request["input"],
                 "decision": decision, "status": status}
        run["log"].append(entry)
        if on_event:
            on_event(entry)

    for step in range(1, max_steps + 1):
        response = client.converse(
            modelId=model, system=[{"text": system}], messages=messages,
            toolConfig={"tools": [tool.spec() for tool in tools]},
            inferenceConfig={"maxTokens": 600, "temperature": 0})
        run["steps"] = step
        run["input_tokens"] += response["usage"]["inputTokens"]
        run["output_tokens"] += response["usage"]["outputTokens"]
        message = response["output"]["message"]
        messages.append(message)

        if response["stopReason"] != "tool_use":
            run["stop"] = response["stopReason"]
            run["answer"] = clean("".join(block.get("text", "") for block in message["content"]))
            break
        if step == max_steps:
            break  # no call left to read the results, so do not run the tools
        if run["input_tokens"] + run["output_tokens"] >= max_tokens_total:
            run["stop"] = "budget"
            break

        results, looping = [], False
        for request in (block["toolUse"] for block in message["content"] if "toolUse" in block):
            tool = by_name.get(request["name"])
            key = (request["name"], json.dumps(request["input"], sort_keys=True))
            seen[key] = seen.get(key, 0) + 1
            if tool is None:
                note(step, request, "unknown_tool", "error")
                results.append(_error(request, f"There is no tool named {request['name']}."))
            elif seen[key] >= 3:
                looping = True
                break
            elif key in done:  # a second request for something that already worked is not run again
                note(step, request, "repeat", "error")
                results.append(_error(request, "You already made this exact call. Use the earlier result."))
            else:
                decision = "auto"
                if tool.writes:
                    if approve is None:
                        decision = "no_approver"
                    elif approve(request["name"], request["input"]):
                        decision = "approved"
                    else:
                        decision = "denied"
                if decision in ("auto", "approved"):
                    try:
                        output = tool.fn(**request["input"])
                        result, status = _result(request, "success", [{"json": output}]), "success"
                        done.add(key)
                    except Exception as error:  # report any failure to the model instead of crashing
                        result, status = _error(request, f"{type(error).__name__}: {error}"), "error"
                else:
                    denials += decision == "denied"
                    result, status = _error(request, DECLINED if decision == "denied"
                                            else "This action needs approval and none is available."), "refused"
                note(step, request, decision, status)
                results.append(result)
        if looping:
            run["stop"] = "repeated_call"
            break
        if denials >= max_denials:
            run["stop"] = "denied"
            break
        messages.append({"role": "user", "content": results})

    run["seconds"] = time.monotonic() - started
    return run
