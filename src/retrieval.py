from minsearch import VectorSearch, Index
from numpy.typing import NDArray
from sentence_transformers import SentenceTransformer # pyright: ignore[reportMissingImports]


# Model has been trained explicitly for question-answering tasks.
# It creates embeddings optimized for finding answers to questions.
embedding_model = SentenceTransformer("multi-qa-distilbert-cos-v1")

# Global vector search index
faq_vindex = VectorSearch()
faq_index = Index(text_fields=["question", "content"], keyword_fields=[])


def _load_embeddings_and_data(embeddings: NDArray, data: list[dict]) -> None:
    global faq_vindex, faq_index

    faq_vindex = VectorSearch()
    faq_index = Index(text_fields=["question", "content"], keyword_fields=[])

    faq_vindex.fit(embeddings, data)
    faq_index.fit(data)


def text_search(query: str):
    """
    Perform a text-based search on the FAQ index.

    Args:
        query (str): The search query string.

    Returns:
        List[Any]: A list of up to 5 search results returned by the FAQ index.
    """
    return faq_index.search(query, num_results=5)


def vector_search(query: str):
    """
    Perform a vector-based search on the FAQ vector index.

    Args:
        query (str): The search query string.

    Returns:
        List[Any]: A list of up to 5 search results returned by the FAQ vector index.
    """
    q = embedding_model.encode(query)
    return faq_vindex.search(q, num_results=5)


def hybrid_search(query: str):
    """
    Perform a hybrid search combining text and vector search results.

    Args:
        query (str): The search query string.

    Returns:
        List[Any]: A list of combined search results from text and vector searches.
    """
    text_results = text_search(query)
    vector_results = vector_search(query)

    # Combine and deduplicate results
    seen_ids = set()
    combined_results = []

    for result in text_results + vector_results:
        if result["filename"] not in seen_ids:
            seen_ids.add(result["filename"])
            combined_results.append(result)

    return combined_results
