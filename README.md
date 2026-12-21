# Bedrock CLI chatbot

A terminal chatbot built directly on the Amazon Bedrock Converse API, with no agent framework. Week 1 of my [Bedrock AI Engineer roadmap](ROADMAP.md).

## What it does

- Streams replies as they are generated and hides the model's `<thinking>` text
- Calls three local tools: `get_time`, `estimate_cost`, `days_between`
- Remembers the conversation and sends only the last 10 turns to the model
- Reports time to first token, token counts and estimated cost after every turn
- Removes a failed or interrupted turn, so the history stays valid

Code: [chatbot.py](src/chatbot.py) (chat loop, stream reader, cost meter), [tools.py](src/tools.py) (tools and safe runner), [test_chatbot.py](tests/test_chatbot.py) (offline tests). Lesson notebooks are in [lessons/](lessons/).

## Layout

| Folder | Contents |
|---|---|
| `src/` | The apps and the code they share |
| `tests/` | Offline tests (no AWS calls) |
| `lessons/` | Notebooks and sample documents, by week |
| `.cache/` | Generated `*.index.json` files (ignored by git, safe to delete) |

## How to run it

You need Python 3.9 or later, an AWS account with access to Amazon Nova Lite, and AWS credentials configured on your machine (for example an AWS CLI profile). The identity needs permission to invoke the model with streaming.

```
pip install boto3 pytest
python src/chatbot.py
```

The region and model are set at the top of `src/chatbot.py` (`eu-north-1`, `eu.amazon.nova-lite-v1:0`).

| Command | Effect |
|---|---|
| `/system <text>` | Replace the system prompt (`/system` alone shows it) |
| `/save` | Write the conversation to `chat-<timestamp>.json` in the current folder |
| `/cost` | Show calls, tokens and estimated cost |
| `/reset` | Clear the history (the cost total stays) |
| `/exit` | Quit |

Run the tests (no AWS calls):

```
python -m pytest -v
```

## The tool loop

```mermaid
flowchart TD
    A[User message] --> B[ConverseStream: last 10 turns + tool definitions]
    B --> C{stopReason}
    C -- tool_use --> D[Run each requested tool]
    D --> E[Add toolResult to history]
    E -- at most 5 model calls --> B
    C -- end_turn --> F[Turn complete]
    C -- other, with usable text --> G[Show a warning, keep the turn]
```

If a request fails, the reply is empty, the user presses Ctrl+C, or the 5-call limit is reached, the whole turn is removed from history. Calls that already finished are still billed.

## Measured cost

One scripted 5-turn conversation, run 3 times on 29 November 2026 with Nova Lite:

1. "My name is Sam."
2. "What time is it in Tokyo?" (tool)
3. "How many days are there from 2026-11-29 to 2026-12-25?" (tool)
4. "Estimate the cost of 5000 input tokens and 1000 output tokens." (tool)
5. "What is my name?"

| Measure | Result over 3 runs |
|---|---|
| Model calls | 8 |
| Input tokens | 7,551 to 7,618 |
| Output tokens | 583 to 594 |
| Estimated cost per conversation | $0.00064 to $0.00065 |
| Time to first visible text | 0.54 to 1.25 s |

Costs are calculated from token counts at $0.065 per 1M input tokens and $0.26 per 1M output tokens. These are the on-demand rates in the AWS price list for `eu-north-1`, checked on 29 November 2026. Prices can change; see the [Amazon Bedrock pricing page](https://aws.amazon.com/bedrock/pricing/). Latency depends on network and service load: a separate run had one turn take 6 s to show its first text.

## Known limitations

- Asked "What is my name?", Nova Lite answered in all 3 runs that it had no access to personal information, while also saying the name was Sam.
- Trimming counts turns, not tokens, so a few very long messages can still be expensive.
- History lives in memory and is lost on exit unless you use `/save`. There is no command to load a saved chat.
- Built for one local user. It has no authentication, rate limit or spending limit.

Saved chats contain everything you typed, so do not commit them.
