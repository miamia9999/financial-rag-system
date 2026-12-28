# Financial RAG System
Scalable RAG system for financial intelligence using Python, LangChain/LlamaIndex, FAISS, and Streamlit.
## Overview
Financial reports are long, dense, and time-consuming to review manually. This project builds an end-to-end RAG pipeline that parses financial PDFs, chunks text, indexes embeddings with FAISS, and answers questions with grounded, source-attributed responses using an LLM.
## What It Does
- Extracts and chunks text from financial PDF reports.
- Indexes text chunks using embeddings and FAISS for fast search.
- Answers questions with source-backed responses using an LLM.
- Compares retrieval performance against a TF-IDF baseline.

## Tech Stack
- **Python**
- **Embeddings:** sentence-transformers (all-MiniLM-L6-v2)
- **Vector Search:** faiss-cpu
- **LLM:** Hugging Face Inference API (Qwen/Qwen3-8B)

## Files
- **src** - Python scripts for parsing, chunking, indexing, RAG search, LLM Q&A, TF-IDF baseline, and evaluation.
- **Figures** - Charts and diagrams.
- **docs** - Final thesis PDF.

## How to Run

1. Install packages:
bash
pip install sentence-transformers faiss-cpu huggingface-hub numpy
## Author
Mai Huynh — Business IT Graduate, Haaga-Helia University of Applied Sciences
