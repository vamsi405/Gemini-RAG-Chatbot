
import streamlit as st

from src.document_processor import (
    extract_documents,
    split_documents
)

from src.vector_store import add_documents

from src.rag_pipeline import generate_answer


st.set_page_config(
    page_title="Enterprise RAG Chatbot",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Enterprise RAG Chatbot")

st.write(
    "Upload your documents and ask questions "
    "based on their content."
)


# --------------------------------
# SESSION STATE
# --------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []


# --------------------------------
# SIDEBAR DOCUMENT UPLOAD
# --------------------------------

st.sidebar.header("Knowledge Base")

uploaded_files = st.sidebar.file_uploader(
    "Upload PDF or TXT documents",
    type=["pdf", "txt"],
    accept_multiple_files=True
)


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

                chunks = split_documents(
                    documents
                )

                if not chunks:
                    raise ValueError(
                        "No readable text found in uploaded documents."
                    )

                add_documents(chunks)

                st.sidebar.success(
                    f"Successfully indexed {len(chunks)} chunks."
                )

        except Exception as error:

            st.sidebar.error(
                f"Processing failed: {error}"
            )


# --------------------------------
# DISPLAY CHAT HISTORY
# --------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("sources"):

            with st.expander("View document sources"):

                for source in message["sources"]:

                    st.write(
                        f"Document: {source['source']} "
                        f"| Page: {source['page']}"
                    )

                    st.caption(source["content"])


# --------------------------------
# USER QUESTION
# --------------------------------

question = st.chat_input(
    "Ask a question about your uploaded documents..."
)


if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        try:

            with st.spinner(
                "Searching documents and generating answer..."
            ):

                result = generate_answer(question)

            answer = result["answer"]
            sources = result["sources"]

            st.markdown(answer)

            if sources:

                with st.expander("View document sources"):

                    for source in sources:

                        st.write(
                            f"Document: {source['source']} "
                            f"| Page: {source['page']}"
                        )

                        st.caption(source["content"])

        except Exception as error:

            answer = (
                f"Unable to process your question: {error}"
            )

            sources = []

            st.error(answer)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources
    })
