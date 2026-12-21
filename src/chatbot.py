"""Week 1 chatbot: Amazon Bedrock Converse with streaming, tool use and a cost meter.

Run:  /opt/miniconda3/envs/AI/bin/python src/chatbot.py
Commands:  /system [text]  /save  /cost  /reset  /exit
"""
import json
import time
from datetime import datetime
from pathlib import Path

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from tools import TOOL_CONFIG, cost_usd, run_tool

REGION = "eu-north-1"
MODEL_ID = "eu.amazon.nova-lite-v1:0"
SYSTEM = ("You are a helpful assistant. Be brief. Use facts the user told you earlier in this chat. "
          "Use a tool only if the question cannot be answered without it.")
MAX_TOKENS = 500
MAX_ROUNDS = 5  # model calls allowed for one user message
MAX_TURNS = 10  # most recent turns sent to the model, including the current one


class ThinkingFilter:
    """Hide <thinking>...</thinking> in streamed text, even when a tag is split across chunks."""

    OPEN, CLOSE = "<thinking>", "</thinking>"

    def __init__(self):
        self.buffer = ""
        self.hidden = False

    def feed(self, chunk):
        """Add a chunk and return the text that is now safe to show."""
        self.buffer += chunk
        visible = ""
        while True:
            tag = self.CLOSE if self.hidden else self.OPEN
            position = self.buffer.find(tag)
            if position == -1:
                break
            if not self.hidden:
                visible += self.buffer[:position]
            self.buffer = self.buffer[position + len(tag):]
            self.hidden = not self.hidden
        # Keep back an ending that could be the start of the next tag.
        keep = next((n for n in range(len(tag) - 1, 0, -1) if self.buffer.endswith(tag[:n])), 0)
        ready, self.buffer = self.buffer[:len(self.buffer) - keep], self.buffer[len(self.buffer) - keep:]
        return visible if self.hidden else visible + ready

    def flush(self):
        rest, self.buffer = ("" if self.hidden else self.buffer), ""
        return rest


def read_stream(events, show):
    """Rebuild the assistant message from stream events. Return (message, stop_reason, usage)."""
    blocks, stop_reason, usage = {}, None, None
    thinking = ThinkingFilter()
    started = False

    def emit(text):
        nonlocal started
        if not started:
            text = text.lstrip()  # skip the blank lines left around hidden reasoning
        if text:
            started = True
            show(text)

    for event in events:
        if "contentBlockStart" in event:
            start = event["contentBlockStart"]
            if "toolUse" in start["start"]:
                blocks[start["contentBlockIndex"]] = {"toolUse": {**start["start"]["toolUse"], "input": ""}}
        elif "contentBlockDelta" in event:
            index = event["contentBlockDelta"]["contentBlockIndex"]
            delta = event["contentBlockDelta"]["delta"]
            if "text" in delta:
                blocks.setdefault(index, {"text": ""})["text"] += delta["text"]
                emit(thinking.feed(delta["text"]))
            elif "toolUse" in delta:
                blocks[index]["toolUse"]["input"] += delta["toolUse"]["input"]  # a piece of a JSON string
        elif "messageStop" in event:
            stop_reason = event["messageStop"]["stopReason"]
        elif "metadata" in event:
            usage = event["metadata"]["usage"]
    emit(thinking.flush())

    content = []
    for _, block in sorted(blocks.items()):
        if "toolUse" in block:
            if stop_reason != "tool_use":
                continue  # a cut-off request has incomplete JSON and must not run
            block["toolUse"]["input"] = json.loads(block["toolUse"]["input"] or "{}")
        elif not block["text"].strip():
            continue  # Converse rejects blank text blocks in history
        content.append(block)
    return {"role": "assistant", "content": content}, stop_reason, usage


class CostMeter:
    def __init__(self):
        self.calls = self.input_tokens = self.output_tokens = 0

    def add(self, usage):
        self.calls += 1
        self.input_tokens += usage["inputTokens"]
        self.output_tokens += usage["outputTokens"]

    @property
    def dollars(self):
        return cost_usd(self.input_tokens, self.output_tokens)

    def summary(self):
        return (f"calls={self.calls} input={self.input_tokens} "
                f"output={self.output_tokens} cost=${self.dollars:.8f}")


def show(text):
    print(text, end="", flush=True)


class FirstTokenTimer:
    """Show text and remember how long the first visible piece took."""

    def __init__(self):
        self.started = time.monotonic()
        self.seconds = None

    def __call__(self, text):
        if self.seconds is None:
            self.seconds = time.monotonic() - self.started
        show(text)


def trim(history, max_turns):
    """Return the last max_turns turns. Cut only where the user typed, so tool pairs stay together."""
    starts = [i for i, message in enumerate(history)
              if message["role"] == "user" and any("text" in block for block in message["content"])]
    if len(starts) <= max_turns:
        return history
    return history[starts[-max_turns]:]


def save_chat(history, system, folder="."):
    """Write the whole conversation to a new JSON file and return its path."""
    path = Path(folder) / f"chat-{datetime.now():%Y%m%d-%H%M%S-%f}.json"
    data = {"model": MODEL_ID, "system": system, "messages": history}
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def answer(client, history, meter, system=SYSTEM, on_text=show):
    """Run the tool loop for the last user message. Return True if the turn completed."""
    for _ in range(MAX_ROUNDS):
        response = client.converse_stream(
            modelId=MODEL_ID,
            system=[{"text": system}],
            messages=trim(history, MAX_TURNS),
            toolConfig=TOOL_CONFIG,
            inferenceConfig={"maxTokens": MAX_TOKENS, "temperature": 0},
        )
        message, stop_reason, usage = read_stream(response["stream"], on_text)
        if any(block.get("text") for block in message["content"]):
            print()
        if usage:
            meter.add(usage)
        if not message["content"]:
            print(f"No usable reply (stop reason: {stop_reason}).")
            return False
        history.append(message)

        if stop_reason != "tool_use":
            if stop_reason != "end_turn":
                print(f"Warning: reply ended with {stop_reason}.")
            return True

        results = []
        for block in message["content"]:
            if "toolUse" in block:
                request = block["toolUse"]
                print(f"  [tool] {request['name']} {request['input']}")
                results.append(run_tool(request))
        history.append({"role": "user", "content": results})
    print("Stopped: too many tool rounds.")
    return False


def main():
    client = boto3.client(
        "bedrock-runtime",
        region_name=REGION,
        config=Config(retries={"max_attempts": 5, "mode": "adaptive"}),
    )
    history, meter, system = [], CostMeter(), SYSTEM
    print(f"Model: {MODEL_ID}. Commands: /system [text] /save /cost /reset /exit")

    while True:
        try:
            text = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not text:
            continue
        if text == "/exit":
            break
        if text == "/reset":
            history = []
            print("History cleared.")
            continue
        if text == "/cost":
            print(meter.summary())
            continue
        if text == "/save":
            try:
                print(f"Saved to {save_chat(history, system)}")
            except OSError as error:
                print(f"Could not save: {error}")
            continue
        if text == "/system" or text.startswith("/system "):
            system = text.removeprefix("/system").strip() or system
            print(f"System prompt: {system}")
            continue

        turn_start = len(history)
        history.append({"role": "user", "content": [{"text": text}]})
        print("bot> ", end="", flush=True)
        completed = False
        timer = FirstTokenTimer()
        try:
            completed = answer(client, history, meter, system, timer)
        except (BotoCoreError, ClientError, json.JSONDecodeError) as error:
            print(f"\nRequest failed: {error}")
        except KeyboardInterrupt:
            print("\nReply stopped.")
        if not completed:
            del history[turn_start:]  # remove the whole turn, including tool messages
            print("This turn was not saved.")
        first = "none" if timer.seconds is None else f"{timer.seconds:.2f}s"
        print(f"[first token {first} | {meter.summary()}]")

    print(f"Session: {meter.summary()}")


if __name__ == "__main__":
    main()
