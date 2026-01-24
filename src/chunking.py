import re

from src.llm import anthropic_llm


def sliding_window(
    seq: list[int], size: int, step: int
) -> list[dict[str, int | list[int]]]:
    if size <= 0 or step <= 0:
        raise ValueError("size and step must be positive")

    n = len(seq)
    result = []
    for i in range(0, n, step):
        chunk = seq[i : i + size]
        result.append({"start": i, "chunk": chunk})
        if i + size >= n:
            break

    return result


def split_markdown_by_level(text: str, level: int = 2):
    """Split markdown text by a specific header level.

    Args:
        text (str): Markdown text to split.
        level (int, optional): Header level to split on (e.g. 2 for '##'). Defaults to 2.

    Returns:
        list[str]: Sections as strings; each section includes the header and its content.
    """

    # This regex matches markdown headers
    # For level 2, it matches lines starting with "## "
    header_pattern = r"^(#{" + str(level) + r"} )(.+)$"
    pattern = re.compile(header_pattern, re.MULTILINE)

    # Split and keep the headers
    parts = pattern.split(text)

    sections = []
    for i in range(1, len(parts), 3):
        # We step by 3 because regex.split() with
        # capturing groups returns:
        # [before_match, group1, group2, after_match, ...]
        # here group1 is "## ", group2 is the header text
        header = parts[i] + parts[i + 1]  # "## " + "Title"
        header = header.strip()

        # Get the content after this header
        content = ""
        if i + 2 < len(parts):
            content = parts[i + 2].strip()

        if content:
            section = f"{header}\n\n{content}"
        else:
            section = header
        sections.append(section)

    return sections


async def intelligent_chunking(text: str):
    prompt_template = """
    Split the provided document into logical sections
    that make sense for a Q&A system.

    Each section should be self-contained and cover
    a specific topic or concept.

    <DOCUMENT>
    {document}
    </DOCUMENT>

    Use this format:

    ## Section Name

    Section content with all relevant details

    ---

    ## Another Section Name

    Another section content

    ---
    """.strip()
    prompt = prompt_template.format(document=text)

    content = ""
    content_block = await anthropic_llm(prompt=prompt, max_tokens=2048)
    for block in content_block:
        if block.type == "text":
            content += block.text

    sections = content.split("\n---\n") if content else []
    sections = [section.strip() for section in sections if section.strip()]
    return sections
