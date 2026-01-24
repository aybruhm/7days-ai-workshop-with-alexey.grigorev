from anthropic import AsyncAnthropic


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
