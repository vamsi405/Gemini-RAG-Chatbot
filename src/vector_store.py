
import os

from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma


OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://host.docker.internal:11434"
)

EMBEDDING_MODEL = os.getenv(
    "OLLAMA_EMBED_MODEL",
    "nomic-embed-text"
)

VECTOR_DB_PATH = os.getenv(
    "CHROMA_DB_PATH",
    "/app/data/chroma"
)


def get_embeddings():

    return OllamaEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=OLLAMA_BASE_URL
    )


def get_vector_store():

    embeddings = get_embeddings()

    vector_store = Chroma(
        collection_name="gemini_rag_documents",
        embedding_function=embeddings,
        persist_directory=VECTOR_DB_PATH
    )

    return vector_store


def add_documents(chunks):

    vector_store = get_vector_store()

    vector_store.add_documents(chunks)

    return vector_store


def search_documents(question, k=4):

    vector_store = get_vector_store()

    results = vector_store.similarity_search(
        question,
        k=k
    )

    return results
