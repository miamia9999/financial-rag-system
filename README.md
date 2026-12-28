# Financial RAG System
Scalable RAG system for financial intelligence using Python, LangChain/LlamaIndex, FAISS, and Streamlit.
## Overview
Financial reports are long, dense, and time-consuming to review manually. This project builds an end-to-end RAG pipeline that parses financial PDFs, chunks text, indexes embeddings with FAISS, and answers questions with grounded, source-attributed responses using an LLM.
## Repository Structure
├── src
│   ├── parse_pdf.py        # Extract text from financial PDF reports
│   ├── chunk_text.py       # Split extracted text into overlapping chunks
│   ├── embeddings.py       # Generate embeddings and build FAISS index
│   ├── rag_search.py       # Vector similarity search over indexed chunks
│   ├── rag_llm.py          # RAG pipeline using Hugging Face Inference API
│   ├── tfidf_baseline.py   # TF-IDF baseline for retrieval comparison
│   ├── evaluation.py       # Retrieval accuracy & latency evaluation
│   └── survey.py           # User evaluation survey analysis
├── Figures                 # Architecture diagrams & evaluation charts
├── docs                    # Final thesis PDF report
└── README.md
