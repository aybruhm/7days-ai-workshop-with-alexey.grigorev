import json
import random
from typing import Any
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from src.types import EvaluationChecklist
from src.utils.archives import read_json_file
from src.logging import log_interaction_to_file, load_log_file
from src.evaluation import llm_as_a_judge, evaluate_log_record
from src.retrieval import _load_embeddings_and_data, embedding_model
from src.agents import faq_agent, faq_agent_v2, question_generator_agent

CURRENT_DIR = Path(__file__).parent
LOG_DIR = CURRENT_DIR.parent.parent / "logs"


async def test_pydantic_ai_agent_logging(user_prompt: str):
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

    agent = faq_agent()
    agent_v2 = faq_agent_v2()

    response = await agent.run(user_prompt=user_prompt)
    response_v2 = await agent_v2.run(user_prompt=user_prompt)

    # Log interaction
    await log_interaction_to_file(
        agent=agent,
        messages=response.new_messages(),
    )
    await log_interaction_to_file(
        agent=agent_v2,
        messages=response_v2.new_messages(),
    )

    print("\n\n---------------\n\nOutput from pydantic-ai agent:")
    print(response.output)
    print("\n\n---------------\n\nOutput from pydantic-ai agent v2:")
    print(response_v2.output)


async def test_pydantic_ai_agent_with_llm_as_a_judge():
    logs_with_faq_agent_v2 = LOG_DIR.glob("faq-agent_v2_*.json")
    log_file = random.choice(list(logs_with_faq_agent_v2))
    log_record = await load_log_file(log_file=log_file)

    eval_agent = await llm_as_a_judge()
    checklist = await evaluate_log_record(eval_agent, log_record)  # type: ignore

    print("\n\n---------------\n\nSummary:")
    print(checklist.summary)

    print("\n\n---------------\n\nEvaluation Checklist:")
    for check in checklist.checklist:
        print(
            f"\nName: {check.name}\nJustification: {check.justification}\nPassed: {check.passed}"
        )


async def test_pydantic_ai_agent_with_batch_eval():
    dtc_faq = await read_json_file(
        filepath="src/static/archives/DataTalksClub_faq.json"
    )
    if not dtc_faq:
        raise ValueError("No documents found in DataTalksClub_faq.json")

    assert isinstance(dtc_faq, list) and isinstance(dtc_faq[0], dict)

    de_dtc_faq = [d for d in dtc_faq if "data-engineering" in d["filename"]]
    sample = random.sample(de_dtc_faq, 10)
    prompt_docs = [d["content"] for d in sample]
    prompt = json.dumps(prompt_docs)

    question_generator = question_generator_agent()
    result = await question_generator.run(prompt)
    questions = result.output.questions

    semaphore = asyncio.Semaphore(10)
    pbar = tqdm(total=len(questions))

    async def _process_question(question: str):
        async with semaphore:
            print(question)
            try:
                faq_agent = faq_agent_v2()
                result = await faq_agent.run(user_prompt=question)
                print(result.output)
                await log_interaction_to_file(
                    faq_agent,  # type: ignore
                    result.new_messages(),
                    source="ai-generated",
                )
                print()
            except Exception as e:
                print(f"Error processing question: {e}")
            finally:
                pbar.update(1)

    # Uncomment below to enable concurrent processing of data generation for questions
    # tasks = [asyncio.create_task(_process_question(q)) for q in questions]
    # await asyncio.gather(*tasks)
    pbar.close()

    eval_set: list[dict[str, Any]] = []
    print(
        f"\nLoading {len(list(LOG_DIR.glob('*.json')))} log records for evaluation..."
    )
    for log_file in LOG_DIR.glob("*.json"):
        if "faq-agent_v2" not in log_file.name:
            continue

        log_record = await load_log_file(log_file=log_file)
        if log_record["source"] != "ai-generated":
            continue

        eval_set.append(log_record)

    print(f"\nLoaded {len(eval_set)} log records for evaluation.")

    eval_results: list[tuple[dict[str, Any], EvaluationChecklist]] = []
    eval_agent = await llm_as_a_judge()
    for log_record in tqdm(eval_set):
        eval_result = await evaluate_log_record(eval_agent, log_record)  # type: ignore
        eval_results.append((log_record, eval_result))

    print(f"\nCompleted evaluation of {len(eval_results)} log records.")

    rows: list[dict[str, Any]] = []
    for log_record, eval_result in eval_results:
        messages = log_record["messages"]

        row = {
            "file": log_record["log_file"].name,
            "question": messages[0]["parts"][0]["content"],
            "answer": messages[-1]["parts"][0]["content"],
        }

        checks = {c.name: c.passed for c in eval_result.checklist}
        row.update(checks)

        rows.append(row)

    df_evals = pd.DataFrame(rows)

    print("\n\n---------------\n\nBatch Evaluation Results:\n")
    print(df_evals.mean(numeric_only=True))


if __name__ == "__main__":
    import asyncio

    # user_input = input("\nEnter your question for the agent: ")
    # default_input = "I just discovered the course, can I join now?"
    # asyncio.run(test_pydantic_ai_agent_logging(user_prompt=user_input or default_input))

    asyncio.run(test_pydantic_ai_agent_with_llm_as_a_judge())

    # asyncio.run(test_pydantic_ai_agent_with_batch_eval())
