# RAG Chatbot - Ollama (CPU)

A local, privacy-first RAG chatbot that answers questions from your PDFs. Runs fully offline on CPU using Ollama.

## Tech Used
Python, Streamlit, LangChain, Ollama, ChromaDB, PyPDF

## Models Used
- **LLM:** qwen2.5:14b (CPU)
- **Embeddings:** nomic-embed-text (CPU)

## Features
- Upload any PDF and ask questions
- PDF chunking (1000 chunk size, 200 overlap)
- Embeddings + retrieval using ChromaDB
- Top 4 relevant chunks used for answering
- Answers only in simple, clear English from PDF context

## How to Run

1. Install Ollama and pull models:
```bash
ollama pull qwen2.5:14b
ollama pull nomic-embed-text