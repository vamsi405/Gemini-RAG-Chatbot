# Enterprise Gemini RAG Chatbot

An enterprise-style Retrieval-Augmented Generation application that allows users to upload documents and ask questions based on their contents.

## Technology Stack

- Python
- Streamlit
- LangChain
- Ollama
- Llama 3.2 1B
- Nomic Embed Text
- ChromaDB
- Docker
- AWS EC2
- Nginx

## Key Features

- PDF and TXT document upload
- Document extraction
- Recursive text chunking
- Embedding generation
- Persistent vector storage
- Semantic similarity retrieval
- Context-based answer generation
- Source document references
- Docker deployment

## Architecture

Upload → Extraction → Chunking → Embeddings → ChromaDB → Retrieval → Llama 3.2 → Answer

## Models

Chat model: llama3.2:1b

Embedding model: nomic-embed-text

## Deployment

The application is containerized using Docker and served through Nginx on AWS EC2.

Uploaded documents and vector database files are excluded from GitHub.
