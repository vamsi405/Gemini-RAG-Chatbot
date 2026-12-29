
import sys
from pathlib import Path

# ==========================================
# PROJECT CONFIGURATION
# ==========================================

# Get project root directory
# Expected Docker location: /app
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Add project root to Python import path
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ==========================================
# IMPORT LIBRARIES
# ==========================================

import streamlit as st

from src.document_processor import (
    extract_documents,
    split_documents
)

from src.vector_store import add_documents

from src.rag_pipeline import generate_answer


# ==========================================
# STREAMLIT PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Enterprise RAG Chatbot",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 enterprise RAG Chatbot")

st.write(
    "Upload your documents and ask questions "
    "based on their content."
)


# ==========================================
# SESSION STATE
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []


# ==========================================
# SIDEBAR - KNOWLEDGE BASE
# ==========================================

st.sidebar.header("Knowledge Base")

uploaded_files = st.sidebar.file_uploader(
    "Upload PDF or TXT documents",
    type=["pdf", "txt"],
    accept_multiple_files=True
)


# ==========================================
# DOCUMENT PROCESSING
# ==========================================

if st.sidebar.button(
    "Process Documents",
    use_container_width=True
):

    if not uploaded_files:

        st.sidebar.warning(
            "Please upload documents first."
        )

    else:

        try:

            with st.spinner(
                "Extracting and processing documents..."
            ):

                documents = extract_documents(
                    uploaded_files
                )

                if not documents:
                    raise ValueError(
                        "No readable text found in uploaded documents."
                    )

                chunks = split_documents(
                    documents
                )

                if not chunks:
                    raise ValueError(
                        "Document splitting produced no chunks."
                    )

                add_documents(chunks)

            st.sidebar.success(
                f"Successfully indexed {len(chunks)} chunks."
            )

        except Exception as error:

            st.sidebar.error(
                f"Document processing failed: {error}"
            )


# ==========================================
# DISPLAY CHAT HISTORY
# ==========================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        sources = message.get("sources", [])

        if sources:

            with st.expander("View Document Sources"):

                for source in sources:

                    st.write(
                        f"Document: {source.get('source', 'Unknown')} "
                        f"| Page: {source.get('page', 'N/A')}"
                    )

                    st.caption(
                        source.get("content", "")
                    )


# ==========================================
# USER QUESTION
# ==========================================

question = st.chat_input(
    "Ask a question about your uploaded documents..."
)


if question:

    # Store user message
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)


    # Generate assistant response
    with st.chat_message("assistant"):

        try:

            with st.spinner(
                "Searching documents and generating answer..."
            ):

                result = generate_answer(question)

            answer = result["answer"]
            sources = result.get("sources", [])

            st.markdown(answer)

            if sources:

                with st.expander("View Document Sources"):

                    for source in sources:

                        st.write(
                            f"Document: {source.get('source', 'Unknown')} "
                            f"| Page: {source.get('page', 'N/A')}"
                        )

                        st.caption(
                            source.get("content", "")
                        )

        except Exception as error:

            answer = (
                f"Unable to process your question: {error}"
            )

            sources = []

            st.error(answer)

        # Store assistant response
        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": sources
        })
