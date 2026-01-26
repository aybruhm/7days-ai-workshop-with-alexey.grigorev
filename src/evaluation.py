import json
from typing import Any

from pydantic_ai import Agent

from src.logging import simplify_log_messages
from src.types import EvaluationChecklist


async def llm_as_a_judge() -> Agent[None, EvaluationChecklist]:
    evaluation_prompt = """
    Use this checklist to evaluate the quality of an AI agent's answer (<ANSWER>) to a user question (<QUESTION>).
    We also include the entire log (<LOG>) for analysis.

    For each item, check if the condition is met. 

    Checklist:

    - instructions_follow: The agent followed the user's instructions (in <INSTRUCTIONS>)
    - instructions_avoid: The agent avoided doing things it was told not to do  
    - answer_relevant: The response directly addresses the user's question  
    - answer_clear: The answer is clear and correct  
    - answer_citations: The response includes proper citations or sources when required  
    - completeness: The response is complete and covers all key aspects of the request
    - tool_call_search: Is the search tool invoked? 

    Output true/false for each check and provide a short explanation for your judgment.
    """.strip()

    eval_agent = Agent(
        name="evaluation-agent",
        model="claude-opus-4-5-20251101",
        instructions=evaluation_prompt,
        output_type=EvaluationChecklist,
    )
    return eval_agent


async def evaluate_log_record(
    eval_agent: Agent,
    log_record: dict[str, Any],
) -> EvaluationChecklist:
    messages = log_record["messages"]

    instructions = log_record["system_prompt"]
    question = messages[0]["parts"][0]["content"]
    answer = messages[-1]["parts"][0]["content"]

    log_simplified = simplify_log_messages(messages)
    log = json.dumps(log_simplified)

    user_prompt_format = """
    <INSTRUCTIONS>{instructions}</INSTRUCTIONS>
    <QUESTION>{question}</QUESTION>
    <ANSWER>{answer}</ANSWER>
    <LOG>{log}</LOG>
    """.strip()
    user_prompt = user_prompt_format.format(
        instructions=instructions, question=question, answer=answer, log=log
    )

    result = await eval_agent.run(user_prompt, output_type=EvaluationChecklist)
    return result.output
