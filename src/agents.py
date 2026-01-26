from pydantic_ai import Agent

from src.retrieval import text_search
from src.types import QuestionsList


question_generation_prompt = """
You are helping to create test questions for an AI agent that answers questions about a data engineering course.

Based on the provided FAQ content, generate realistic questions that students might ask.

The questions should:

- Be natural and varied in style
- Range from simple to complex
- Include both specific technical questions and general course questions

Generate one question for each record.
""".strip()


faq_system_prompt = """
You are a helpful assistant for a course.

Use the search tool to find relevant information from the course materials before answering questions.

If you can find specific information through search, use it to provide accurate answers.
If the search doesn't return relevant results, let the user know and provide general guidance.
"""

faq_system_prompt_v2 = """
You are a helpful assistant for a course.  

Use the search tool to find relevant information from the course materials before answering questions.  

If you can find specific information through search, use it to provide accurate answers.

Always include references by citing the filename of the source material you used.  
When citing the reference, replace "faq-main" by the full path to the GitHub repository: "https://github.com/DataTalksClub/faq/blob/main/"
Format: [LINK TITLE](FULL_GITHUB_LINK)

If the search doesn't return relevant results, let the user know and provide general guidance.  
""".strip()


def question_generator_agent() -> Agent[None, QuestionsList]:
    agent = Agent(
        name="question_generator",
        instructions=question_generation_prompt,
        model="claude-sonnet-4-5-20250929",
        output_type=QuestionsList,
    )
    return agent


def faq_agent() -> Agent:
    agent = Agent(
        name="faq-agent",
        tools=[text_search],
        model="claude-sonnet-4-5-20250929",
        instructions=faq_system_prompt,
    )
    return agent


def faq_agent_v2() -> Agent:
    agent = Agent(
        name="faq-agent_v2",
        tools=[text_search],
        model="claude-sonnet-4-5-20250929",
        instructions=faq_system_prompt_v2,
    )
    return agent
