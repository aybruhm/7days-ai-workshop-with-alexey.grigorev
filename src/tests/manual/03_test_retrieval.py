import asyncio

from tqdm.auto import tqdm
import numpy as np
from minsearch import Index

from src.utils.archives import read_json_file
from src.chunking import sliding_window
from src.retrieval import (
    _load_embeddings_and_data,
    vector_search,
    embedding_model,
    hybrid_search,
)


async def test_evidentlyai_docs_retrieval_with_minsearch():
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

    index = Index(
        text_fields=["chunk", "title", "description", "filename"], keyword_fields=[]
    )
    index.fit(evidently_chunks)

    query = "What should be in a test dataset for AI evaluation?"
    results = index.search(query)

    print(f"Search results for query '{query}':")
    for result in results:
        print(result)


async def test_datatalks_club_faq_retrieval_with_minsearch():
    dtc_faq = await read_json_file(
        filepath="src/static/archives/DataTalksClub_faq.json"
    )
    if not dtc_faq:
        raise ValueError("No documents found in DataTalksClub_faq.json")

    assert isinstance(dtc_faq, list) and isinstance(dtc_faq[0], dict)

    de_dtc_faq = [d for d in dtc_faq if "data-engineering" in d["filename"]]

    faq_index = Index(text_fields=["question", "content"], keyword_fields=[])
    faq_index.fit(de_dtc_faq)

    query = "What should be in a test dataset for AI evaluation?"
    results = faq_index.search(query)

    print(f"Search results for query '{query}':")
    for result in results:
        print(result)


async def test_retrieval_vector_search():
    dtc_faq = await read_json_file(
        filepath="src/static/archives/DataTalksClub_faq.json"
    )
    if not dtc_faq:
        raise ValueError("No documents found in DataTalksClub_faq.json")

    assert isinstance(dtc_faq, list) and isinstance(dtc_faq[0], dict)

    de_dtc_faq = [d for d in dtc_faq if "data-engineering" in d["filename"]]
    record = de_dtc_faq[2]
    text = record["question"] + " " + record["content"]
    v_doc = embedding_model.encode(text)

    query = "I just found out about the course. Can I enroll now?"
    v_query = embedding_model.encode(query)
    similarity = v_query.dot(v_doc)
    print(f"Cosine similarity between query and document: {similarity}")

    faq_embeddings = []

    for d in tqdm(de_dtc_faq):
        text = d["question"] + " " + d["content"]
        v = embedding_model.encode(text)
        faq_embeddings.append(v)

    faq_embeddings = np.array(faq_embeddings)
    _load_embeddings_and_data(faq_embeddings, de_dtc_faq)

    query = "Can I join the course now?"
    results = vector_search(query=query)
    print(f"Search results for query '{query}':")
    for result in results:
        print(
            f"Question: {result['question']}\nAnswer: {result['content']}",
            end="\n\n-------\n\n",
        )


async def test_retrieval_hybrid_search():
    dtc_faq = await read_json_file(
        filepath="src/static/archives/DataTalksClub_faq.json"
    )
    if not dtc_faq:
        raise ValueError("No documents found in DataTalksClub_faq.json")

    assert isinstance(dtc_faq, list) and isinstance(dtc_faq[0], dict)

    de_dtc_faq = [d for d in dtc_faq if "data-engineering" in d["filename"]]
    record = de_dtc_faq[2]
    text = record["question"] + " " + record["content"]
    v_doc = embedding_model.encode(text)

    query = "I just found out about the course. Can I enroll now?"
    v_query = embedding_model.encode(query)
    similarity = v_query.dot(v_doc)
    print(f"Cosine similarity between query and document: {similarity}")

    faq_embeddings = []

    for d in tqdm(de_dtc_faq):
        text = d["question"] + " " + d["content"]
        v = embedding_model.encode(text)
        faq_embeddings.append(v)

    faq_embeddings = np.array(faq_embeddings)
    _load_embeddings_and_data(faq_embeddings, de_dtc_faq)

    query = "Can I join the course now?"
    results = hybrid_search(query=query)
    print(f"Search results for query '{query}':")
    for result in results:
        print(
            f"Question: {result['question']}\nAnswer: {result['content']}",
            end="\n\n-------\n\n",
        )


if __name__ == "__main__":
    # asyncio.run(test_evidentlyai_docs_retrieval_with_minsearch())
    # asyncio.run(test_datatalks_club_faq_retrieval_with_minsearch())
    # asyncio.run(test_retrieval_vector_search())
    asyncio.run(test_retrieval_hybrid_search())
