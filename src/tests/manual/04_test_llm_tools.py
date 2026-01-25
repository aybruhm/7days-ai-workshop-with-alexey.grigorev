import json

from tqdm.auto import tqdm
import numpy as np
from pydantic_ai import Agent  # pyright: ignore[reportMissingImports]

from src.llm import anthropic_llm_with_search_tool
from src.retrieval import text_search
from src.utils.archives import read_json_file
from src.retrieval import (
    _load_embeddings_and_data,
    embedding_model,
)

system_prompt = """
You are a helpful assistant for a course.

Use the search tool to find relevant information from the course materials before answering questions.

If you can find specific information through search, use it to provide accurate answers.
If the search doesn't return relevant results, let the user know and provide general guidance.
"""


async def test_llm_invoke_with_search_tool():
    dtc_faq = await read_json_file(
        filepath="src/static/archives/DataTalksClub_faq.json"
    )
    if not dtc_faq:
        raise ValueError("No documents found in DataTalksClub_faq.json")

    assert isinstance(dtc_faq, list) and isinstance(dtc_faq[0], dict)

    faq_embeddings = []
    de_dtc_faq = [d for d in dtc_faq if "data-engineering" in d["filename"]]

    for d in tqdm(de_dtc_faq):
        text = d["question"] + " " + d["content"]
        v = embedding_model.encode(text)
        faq_embeddings.append(v)

    faq_embeddings = np.array(faq_embeddings)
    _load_embeddings_and_data(faq_embeddings, de_dtc_faq)

    prompt = "I just discovered the course, can I join now?"
    response = await anthropic_llm_with_search_tool(
        prompt=prompt,
        max_tokens=512,
        system_prompt=system_prompt,
    )
    tool_call = response[0]

    call_output = {}
    search_results = []
    if tool_call.type == "tool_use":
        tool_name = tool_call.name
        tool_args = tool_call.input

        if tool_name == "text_search":
            query = tool_args.get("query", "")
            search_results = text_search(query=query)  # type: ignore

            # Store the search results
            call_output["type"] = tool_call.type
            call_output["id"] = tool_call.id
            call_output["name"] = tool_name
            call_output["input"] = tool_args

    # Prepare messages for the next LLM call
    assistant_message = {
        "role": "assistant",
        "content": [call_output],
    }

    # Prepare tool result message
    tool_result_message = {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": tool_call.id,  # type: ignore
                "content": json.dumps(search_results),
            }
        ],
    }

    print("\n\nAssistant message with tool call:")
    print(assistant_message)

    print("\n\nTool result message:")
    print(tool_result_message)

    response = await anthropic_llm_with_search_tool(
        prompt=prompt,
        max_tokens=512,
        system_prompt=system_prompt,
        assistant_messages=[assistant_message, tool_result_message],
    )

    print("\n\n---------------\n\nOutput:")
    print(response[0].text)  # type: ignore


async def test_pydantic_ai_agent_with_search_tool():
    agent = Agent(
        name="faq-agent",
        tools=[text_search],
        model="claude-sonnet-4-5-20250929",
        instructions=system_prompt,
    )

    prompt = "I just discovered the course, can I join now?"
    response = await agent.run(user_prompt=prompt)

    print("\n\nAgent's reasoning:")
    print(response.new_messages())

    print("\n\n---------------\n\nOutput from pydantic-ai agent:")
    print(response.output)


if __name__ == "__main__":
    import asyncio

    # asyncio.run(test_llm_invoke_with_search_tool())
    asyncio.run(test_pydantic_ai_agent_with_search_tool())
