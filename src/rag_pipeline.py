
import os

from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage

from src.vector_store import search_documents


CHAT_MODEL = os.getenv(
    "OLLAMA_MODEL",
    "llama3.2:1b"
)

OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://host.docker.internal:11434"
)


def generate_answer(question):

    retrieved_docs = search_documents(
        question,
        k=4
    )

    if not retrieved_docs:

        return {
            "answer": (
                "The information is not available "
                "in the uploaded documents."
            ),
            "sources": []
        }

    context = "\n\n".join(
        [
            f"Source: {doc.metadata.get('source', 'Unknown')}, "
            f"Page: {doc.metadata.get('page', 'Unknown')}\n"
            f"{doc.page_content}"
            for doc in retrieved_docs
        ]
    )

    llm = ChatOllama(
        model=CHAT_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0.1
    )

    system_prompt = """
    You are an enterprise document question-answering assistant.

    Answer using ONLY the supplied document context.

    Rules:
    1. Do not invent information.
    2. Do not use external knowledge.
    3. If the answer is not present, say:
       The information is not available in the uploaded documents.
    4. Provide a clear and concise answer.
    5. Mention supporting document sources and page numbers.
    """

    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(
            content=f"""
            DOCUMENT CONTEXT:

            {context}

            USER QUESTION:

            {question}
            """
        )
    ])

    sources = [
        {
            "source": doc.metadata.get("source", "Unknown"),
            "page": doc.metadata.get("page", "Unknown"),
            "content": doc.page_content
        }
        for doc in retrieved_docs
    ]

    return {
        "answer": response.content,
        "sources": sources
    }
