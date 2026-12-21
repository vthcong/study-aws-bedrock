"""Terminal chatbot on Amazon Bedrock with streaming and a cost meter.

Run:  /opt/miniconda3/envs/AI/bin/python src/chat.py
Commands:  /cost  /reset  /exit
"""
import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

REGION = "eu-north-1"
MODEL_ID = "eu.amazon.nova-lite-v1:0"
SYSTEM = "You are a helpful assistant. Use facts the user told you earlier in this chat. Be brief."
MAX_TOKENS = 500
# USD per 1 million tokens: (input, output). checked against the AWS price list (eu-north-1) on 2026-11-29.
PRICES = {MODEL_ID: (0.065, 0.26)}


def stream_reply(client, history):
    """Print the reply as it arrives. Return (text, stop_reason, usage)."""
    response = client.converse_stream(
        modelId=MODEL_ID,
        system=[{"text": SYSTEM}],
        messages=history,
        inferenceConfig={"maxTokens": MAX_TOKENS, "temperature": 0.3},
    )
    parts, stop_reason, usage = [], None, None
    for event in response["stream"]:
        if "contentBlockDelta" in event:
            chunk = event["contentBlockDelta"]["delta"].get("text", "")
            print(chunk, end="", flush=True)
            parts.append(chunk)
        elif "messageStop" in event:
            stop_reason = event["messageStop"]["stopReason"]
        elif "metadata" in event:
            usage = event["metadata"]["usage"]
    print()
    return "".join(parts), stop_reason, usage


def cost_usd(input_tokens, output_tokens):
    input_rate, output_rate = PRICES[MODEL_ID]
    return (input_tokens * input_rate + output_tokens * output_rate) / 1_000_000


def main():
    client = boto3.client(
        "bedrock-runtime",
        region_name=REGION,
        config=Config(retries={"max_attempts": 5, "mode": "adaptive"}),
    )
    history = []
    total_in = total_out = 0
    print(f"Model: {MODEL_ID}. Commands: /cost /reset /exit")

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
            print(f"input={total_in} output={total_out} cost=${cost_usd(total_in, total_out):.8f}")
            continue

        history.append({"role": "user", "content": [{"text": text}]})
        print("bot> ", end="", flush=True)
        try:
            reply, stop_reason, usage = stream_reply(client, history)
        except (BotoCoreError, ClientError) as error:
            history.pop()  # drop the unanswered turn so roles keep alternating
            print(f"\nRequest failed: {error}")
            continue
        except KeyboardInterrupt:
            history.pop()
            print("\nReply stopped. This turn was not saved.")
            continue

        if reply:
            history.append({"role": "assistant", "content": [{"text": reply}]})
        else:
            history.pop()
        if usage:
            total_in += usage["inputTokens"]
            total_out += usage["outputTokens"]
            print(f"[in {usage['inputTokens']} | out {usage['outputTokens']} | "
                  f"total ${cost_usd(total_in, total_out):.8f}]")
        if stop_reason == "max_tokens":
            print("Warning: reply cut off at max_tokens.")

    print(f"Session cost: ${cost_usd(total_in, total_out):.8f}")


if __name__ == "__main__":
    main()
