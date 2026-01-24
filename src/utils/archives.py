import json
from typing import Any

import aiofiles


async def save_json_file(filepath: str, content: list[Any] | dict[str, Any]):
    """Save JSON content to a file asynchronously.

    Args:
        filepath (str): The path where the JSON file will be saved.
        content (list[Any] | dict[str, Any]): The content to save as JSON.
    """

    async with aiofiles.open(filepath, "w", encoding="utf-8") as f:
        await f.write(json.dumps(content, indent=4))


async def read_json_file(filepath: str) -> list[Any] | dict[str, Any]:
    """Read JSON content from a file asynchronously.

    Args:
        filepath (str): The path of the JSON file to read.

    Returns:
        The content of the JSON file as a list or dictionary.
    """

    async with aiofiles.open(filepath, "r", encoding="utf-8") as f:
        content = await f.read()
        return json.loads(content)
