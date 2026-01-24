import asyncio
from src.utils.archives import read_json_file
from src.chunking import sliding_window, split_markdown_by_level, intelligent_chunking


async def test_simple_chunking():
    evidently_chunks = []
    evidently_docs = await read_json_file(
        filepath="src/static/archives/evidentlyai_docs.json"
    )
    if not evidently_docs:
        raise ValueError("No documents found in evidentlyai_docs.json")

    assert isinstance(evidently_docs, list) and isinstance(evidently_docs[0], dict)

    for doc in evidently_docs:
        doc_copy = doc.copy()
        doc_content = doc_copy.pop("content")
        chunks = sliding_window(doc_content, 2000, 1000)
        for chunk in chunks:
            chunk.update(doc_copy)
        evidently_chunks.extend(chunks)

    return evidently_chunks


async def test_splitting_by_paragraphs():
    evidently_chunks = []
    evidently_docs = await read_json_file(
        filepath="src/static/archives/DataTalksClub_faq.json"
    )
    if not evidently_docs:
        raise ValueError("No documents found in DataTalksClub_faq.json")

    assert isinstance(evidently_docs, list) and isinstance(evidently_docs[0], dict)

    for doc in evidently_docs:
        doc_copy = doc.copy()
        doc_content = doc_copy.pop("content")
        sections = split_markdown_by_level(doc_content, level=2)
        for section in sections:
            section_doc = doc_copy.copy()
            section_doc["section"] = section
            evidently_chunks.append(section_doc)

    return evidently_chunks


async def test_intelligent_chunking():
    evidently_chunks = []
    evidently_docs = await read_json_file(
        filepath="src/static/archives/evidentlyai_docs.json"
    )
    if not evidently_docs:
        raise ValueError("No documents found in evidentlyai_docs.json")

    assert isinstance(evidently_docs, list) and isinstance(evidently_docs[0], dict)

    for doc in evidently_docs:
        doc_copy = doc.copy()
        doc_content = doc_copy.pop("content")
        sections = await intelligent_chunking(doc_content)
        for section in sections:
            section_doc = doc_copy.copy()
            section_doc["section"] = section
            evidently_chunks.append(section_doc)

    return evidently_chunks


if __name__ == "__main__":
    chunks = asyncio.run(test_simple_chunking())
    print(f"Created {len(chunks)} chunks from evidentlyai/docs repository.")
    for i, chunk in enumerate(chunks):
        print(f"\n--- Chunk {i + 1} ---")
        print(f"Start index: {chunk['start']}")
        print(f"Metadata: { {k: v for k, v in chunk.items() if k != 'chunk'} }")
        print(f"Content snippet: {chunk['chunk'][:100]}...")

    sections = asyncio.run(test_splitting_by_paragraphs())
    print(f"\nCreated {len(sections)} sections from evidentlyai/docs repository.")
    for i, section in enumerate(sections):
        print(f"\n--- Section {i + 1} ---")
        print(f"Metadata: { {k: v for k, v in section.items() if k != 'section'} }")
        print(f"Section snippet: {section['section'][:100]}...")

    intelligent_sections = asyncio.run(test_intelligent_chunking())
    print(
        f"\nCreated {len(intelligent_sections)} intelligent sections from evidentlyai/docs repository."
    )
    for i, section in enumerate(intelligent_sections):
        print(f"\n--- Intelligent Section {i + 1} ---")
        print(f"Metadata: { {k: v for k, v in section.items() if k != 'section'} }")
        print(f"Section snippet: {section['section'][:100]}...")
