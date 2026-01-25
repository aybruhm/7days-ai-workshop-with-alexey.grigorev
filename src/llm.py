from typing import Any

from anthropic import AsyncAnthropic

from src.tools import text_search_tool


anthropic_client = AsyncAnthropic()


async def anthropic_llm(
    prompt: str,
    max_tokens: int = 1024,
    model: str = "claude-sonnet-4-5-20250929",
):
    """Generate text using the Anthropic Claude model.

    Args:
        prompt (str): The input prompt to generate text from.
        max_tokens (int): The maximum number of tokens to generate.
        model (str): The Anthropic model to use.

    Returns:
        str: The generated text.
    """

    messages = [
        {"role": "user", "content": prompt},
    ]
    try:
        response = await anthropic_client.messages.create(
            model=model,
            system="You are a helpful assistant.",
            messages=messages,  # type: ignore
            temperature=0.5,
            max_tokens=max_tokens,
        )
        return response.content
    except Exception as e:
        print(f"Error during Anthropic API call: {e}")
        raise e


async def anthropic_llm_with_search_tool(
    prompt: str,
    max_tokens: int = 1024,
    system_prompt: str | None = None,
    assistant_messages: list[dict[str, Any]] | None = None,
    model: str = "claude-sonnet-4-5-20250929",
):
    """Generate text using the Anthropic Claude model with tool support.

    Args:
        prompt (str): The input prompt to generate text from.
        max_tokens (int): The maximum number of tokens to generate.
        system_prompt (str | None): Optional system prompt to guide the model.
        assistant_messages (list[dict[str, Any]] | None): Previous assistant messages for context.
        model (str): The Anthropic model to use.

    Returns:
        list[ContentBlock]: The generated content block.
    """

    messages = [
        {"role": "user", "content": prompt},
    ]
    if assistant_messages is not None:
        messages.extend(assistant_messages)

    try:
        response = await anthropic_client.messages.create(
            model=model,
            system=system_prompt or "You are a helpful assistant for a course.",
            messages=messages,  # type: ignore
            tools=[text_search_tool],  # type: ignore
            temperature=0.5,
            max_tokens=max_tokens,
        )
        return response.content
    except Exception as e:
        print(f"Error during Anthropic API call with tools: {e}")
        raise e