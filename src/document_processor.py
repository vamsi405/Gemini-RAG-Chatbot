
from io import BytesIO

from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def extract_documents(uploaded_files):

    documents = []

    for file in uploaded_files:

        filename = file.name
        content = file.getvalue()

        if filename.lower().endswith(".pdf"):

            reader = PdfReader(BytesIO(content))

            for page_number, page in enumerate(reader.pages, start=1):

                text = page.extract_text() or ""

                if text.strip():

                    documents.append(
                        Document(
                            page_content=text,
                            metadata={
                                "source": filename,
                                "page": page_number
                            }
                        )
                    )

        elif filename.lower().endswith(".txt"):

            text = content.decode(
                "utf-8",
                errors="replace"
            )

            if text.strip():

                documents.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": filename,
                            "page": 1
                        }
                    )
                )

        else:
            raise ValueError(
                f"Unsupported file type: {filename}"
            )

    return documents


def split_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = splitter.split_documents(documents)

    return chunks

