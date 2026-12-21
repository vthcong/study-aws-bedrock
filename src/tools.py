"""Tools the chatbot may call: the functions, their descriptions and a safe runner."""
from datetime import date, datetime
from zoneinfo import ZoneInfo

# USD per 1 million tokens: (input, output). checked against the AWS price list (eu-north-1) on 2026-11-29.
INPUT_PRICE, OUTPUT_PRICE = 0.065, 0.26


def cost_usd(input_tokens, output_tokens):
    return (input_tokens * INPUT_PRICE + output_tokens * OUTPUT_PRICE) / 1_000_000


def get_time(timezone):
    now = datetime.now(ZoneInfo(timezone))
    return {"timezone": timezone, "time": now.strftime("%Y-%m-%d %H:%M"), "weekday": now.strftime("%A")}


def estimate_cost(input_tokens, output_tokens):
    if input_tokens < 0 or output_tokens < 0:
        raise ValueError("token counts cannot be negative")
    return {"usd": round(cost_usd(input_tokens, output_tokens), 8)}


def days_between(start_date, end_date):
    days = (date.fromisoformat(end_date) - date.fromisoformat(start_date)).days
    return {"days": days}  # negative when end_date is earlier


TOOLS = {"get_time": get_time, "estimate_cost": estimate_cost, "days_between": days_between}


def _spec(name, description, properties):
    schema = {"type": "object", "properties": properties, "required": list(properties)}
    return {"toolSpec": {"name": name, "description": description, "inputSchema": {"json": schema}}}


TOOL_CONFIG = {"tools": [
    _spec("get_time", "Get the current date and time in a given IANA time zone.",
          {"timezone": {"type": "string", "description": "IANA name, for example Europe/London"}}),
    _spec("estimate_cost", "Calculate the US dollar cost of a Nova Lite call from its token counts.",
          {"input_tokens": {"type": "integer"}, "output_tokens": {"type": "integer"}}),
    _spec("days_between", "Count the days from one calendar date to another.",
          {"start_date": {"type": "string", "description": "YYYY-MM-DD"},
           "end_date": {"type": "string", "description": "YYYY-MM-DD"}}),
]}


def run_tool(request):
    """Run one toolUse request and always return a toolResult block."""
    try:
        output = TOOLS[request["name"]](**request["input"])
        result = {"content": [{"json": output}]}
    except Exception as error:  # report any failure to the model instead of crashing
        result = {"content": [{"text": f"{type(error).__name__}: {error}"}], "status": "error"}
    return {"toolResult": {"toolUseId": request["toolUseId"], **result}}
