import json
import secrets
from typing import Any
from pathlib import Path
from datetime import datetime

import aiofiles
from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessagesTypeAdapter


LOG_DIR = Path("src/logs")
LOG_DIR.mkdir(exist_ok=True)


def serializer(obj: Any):
    if isinstance(obj, datetime):
        return obj.isoformat()
    raise TypeError(f"Type {type(obj)} not serializable")


def log_entry(
    agent: Agent,
    messages: list[Any],
    source="user",
):
    """
    Create a log entry for an agent interaction.

    Args:
        agent (Agent): The agent involved in the interaction.
        messages (list[Any]): The list of messages exchanged.
        source (str, optional): The source of the interaction. Defaults to "user".

    Returns:
        dict: A dictionary representing the log entry.
    """
    tools = []

    for ts in agent.toolsets:
        tools.extend(ts.tools.keys())  # type: ignore

    dict_messages = ModelMessagesTypeAdapter.dump_python(messages)

    return {
        "agent_name": agent.name,
        "system_prompt": agent._instructions,
        "provider": agent.model.system,  # type: ignore
        "model": agent.model.model_name,  # type: ignore
        "tools": tools,
        "messages": dict_messages,
        "source": source,
    }


async def log_interaction_to_file(
    agent: Agent,
    messages: list[Any],
    source="user",
):
    """
    Log the interaction of an agent to a JSON file.

    Args:
        agent (Agent): The agent involved in the interaction.
        messages (list[Any]): The list of messages exchanged.
        source (str, optional): The source of the interaction. Defaults to "user".

    Returns:
        Path: The file path where the interaction was logged.
    """
    entry = log_entry(agent, messages, source)

    ts = entry["messages"][-1]["timestamp"]
    assert isinstance(ts, datetime), "Timestamp should be a datetime object"

    ts_obj = datetime.fromisoformat(ts.isoformat())
    ts_str = ts_obj.strftime("%Y%m%d_%H%M%S")
    rand_hex = secrets.token_hex(3)

    filename = f"{agent.name}_{ts_str}_{rand_hex}.json"
    filepath = LOG_DIR / filename

    async with aiofiles.open(filepath, "w", encoding="utf-8") as f_out:
        await f_out.write(
            json.dumps(
                entry,
                indent=2,
                default=serializer,
            )
        )

    return filepath


async def load_log_file(log_file: Path) -> dict[str, Any]:
    """
    Load a log file and return its content as a dictionary.

    Args:
        log_file (Path): The path to the log file to be loaded.

    Returns:
        dict[str, Any]: The content of the log file as a dictionary.
    """
    async with aiofiles.open(log_file, "r") as f_in:
        content = await f_in.read()
        log_data = json.loads(content)
        log_data["log_file"] = log_file
        return log_data


def simplify_log_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Simplify log messages by removing unnecessary fields to reduce size.

    Args:
        messages (list[dict[str, Any]]): The list of log messages to simplify.

    Returns:
        list[dict[str, Any]]: The simplified list of log messages.
    """
    log_simplified = []

    for m in messages:
        parts = []

        for original_part in m["parts"]:
            part = original_part.copy()
            kind = part["part_kind"]

            if kind == "user-prompt":
                del part["timestamp"]
            if kind == "tool-call":
                del part["tool_call_id"]
            if kind == "tool-return":
                del part["tool_call_id"]
                del part["metadata"]
                del part["timestamp"]
                # Replace actual search results with placeholder to save tokens
                part["content"] = "RETURN_RESULTS_REDACTED"
            if kind == "text":
                del part["id"]

            parts.append(part)

        message = {"kind": m["kind"], "parts": parts}

        log_simplified.append(message)
    return log_simplified
