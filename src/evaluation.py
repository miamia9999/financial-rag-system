from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os

# LOAD DATA
print("Loading...")
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
index = faiss.read_index("faiss_index.bin")
with open("chunks_metadata.pkl", "rb") as f:
    metadata = pickle.load(f)

chunks = metadata["chunks"]
sources = metadata["sources"]

# Build TF-IDF
vectorizer = TfidfVectorizer(max_features=10000, stop_words="english")
tfidf_matrix = vectorizer.fit_transform(chunks)
print(" Ready!")

# TEST QUESTIONS
test_questions = [
    # Goldman Sachs
    {"query": "What was the net revenue of Goldman Sachs in 2024?", "expected": "2024-annual-report"},
    {"query": "What is Goldman Sachs return on equity in 2024?", "expected": "2024-annual-report"},
    {"query": "What is Goldman Sachs book value per share?", "expected": "2024-annual-report"},

    # Sampo
    {"query": "What dividend per share did Sampo propose?", "expected": "sampo2024"},
    {"query": "What is Sampo combined ratio in 2024?", "expected": "sampo2024"},
    {"query": "What is Sampo underwriting result?", "expected": "sampo2023"},

    # Bank of America
    {"query": "What are the total assets of Bank of America?", "expected": "BAC"},
    {"query": "What is Bank of America net income in 2024?", "expected": "BAC+2024"},
    {"query": "What is Bank of America revenue from global markets?", "expected": "BAC"},

    # Visa
    {"query": "What is Visa net revenue in 2024?", "expected": "Visa-Fiscal-2024"},
    {"query": "What is Visa total operating expenses?", "expected": "Visa-Fiscal-2024"},
    {"query": "What is Visa earnings per share in 2023?", "expected": "Visa-Inc-Fiscal-2023"},

    # CapMan
    {"query": "What is CapMan dividend distribution?", "expected": "CapMan"},
    {"query": "What is CapMan total revenue in 2025?", "expected": "CapMan-Annual-Report-2025"},

    # JPMorgan
    {"query": "What is JPMorgan Chase total net revenue?", "expected": "annual_report_2025"},
    {"query": "What is JPMorgan net income in 2025?", "expected": "annual_report_2025"},
    {"query": "What is JPMorgan return on tangible common equity?", "expected": "annual_report_2025"},

    # Taaleri
    {"query": "What is Taaleri total equity?", "expected": "Taaleri"},
    {"query": "What is Taaleri operating profit in 2024?", "expected": "Taaleri_Plc_Annual_Report_2024"},

    # Oma Savings Bank
    {"query": "What is Oma Savings Bank net interest income?", "expected": "omasp"},
    {"query": "What is Oma Savings Bank loan portfolio?", "expected": "omasp"},
]

# SEARCH FUNCTIONS
def tfidf_search(query, top_k=3):
    query_vec = vectorizer.transform([query])
    scores = cosine_similarity(query_vec, tfidf_matrix).flatten()
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [sources[i] for i in top_indices]

def rag_search(query, top_k=3):
    query_vec = embedding_model.encode([query])
    distances, indices = index.search(np.array(query_vec), top_k)
    return [sources[i] for i in indices[0]]

# EVALUATION
print("\n" + "="*60)
print("EVALUATION: TF-IDF vs RAG")
print("="*60)

tfidf_correct = 0
rag_correct = 0

for q in test_questions:
    query = q["query"]
    expected = q["expected"]

    tfidf_results = tfidf_search(query)
    rag_results = rag_search(query)

    tfidf_hit = any(expected in r for r in tfidf_results)
    rag_hit = any(expected in r for r in rag_results)

    if tfidf_hit:
        tfidf_correct += 1
    if rag_hit:
        rag_correct += 1

    print(f"\nQ: {query}")
    print(f"   TF-IDF: {'[CORRECT]' if tfidf_hit else '[WRONG]'} | {tfidf_results[0]}")
    print(f"   RAG:    {'[CORRECT]' if rag_hit else '[WRONG]'} | {rag_results[0]}")

# RESULTS
total = len(test_questions)
print("\n" + "="*60)
print("RESULTS SUMMARY")
print("="*60)
print(f"TF-IDF Accuracy: {tfidf_correct}/{total} = {tfidf_correct/total*100:.1f}%")
print(f"RAG Accuracy:    {rag_correct}/{total} = {rag_correct/total*100:.1f}%")
print("="*60)

# =====================
# SAVE RESULTS TO FILE
# =====================
with open("phase2_progress_summary.txt", "w", encoding="utf-8") as f:
    f.write("THESIS PHASE 2 - PROGRESS SUMMARY\n")
    f.write("Author: Mai Huynh (2501006)\n")
    f.write("Date: August 2026\n")
    f.write("Thesis Topic: RAG-Based Financial Report Analysis System\n")
    f.write("Advisor: Ville Pennanen\n\n")
    
    f.write("="*60 + "\n")
    f.write("PHASE 2 OBJECTIVES\n")
    f.write("="*60 + "\n")
    f.write("1. Build semantic embeddings (sentence-transformers)\n")
    f.write("2. Build vector database (FAISS)\n")
    f.write("3. Build RAG pipeline with LLM (Qwen2.5-7B)\n")
    f.write("4. Evaluate and compare TF-IDF vs RAG\n\n")

    f.write("="*60 + "\n")
    f.write("EVALUATION RESULTS\n")
    f.write("="*60 + "\n")
    f.write(f"Total test questions: {total}\n")
    f.write(f"TF-IDF Accuracy: {tfidf_correct}/{total} = {tfidf_correct/total*100:.1f}%\n")
    f.write(f"RAG Accuracy:    {rag_correct}/{total} = {rag_correct/total*100:.1f}%\n")
    f.write(f"RAG improvement over TF-IDF: {(rag_correct-tfidf_correct)/total*100:.1f}%\n\n")

    f.write("="*60 + "\n")
    f.write("DETAILED RESULTS\n")
    f.write("="*60 + "\n")
    for q in test_questions:
        query = q["query"]
        expected = q["expected"]
        tfidf_results = tfidf_search(query)
        rag_results = rag_search(query)
        tfidf_hit = any(expected in r for r in tfidf_results)
        rag_hit = any(expected in r for r in rag_results)
        f.write(f"\nQ: {query}\n")
        f.write(f"   TF-IDF: {'CORRECT' if tfidf_hit else 'WRONG'} | {tfidf_results[0]}\n")
        f.write(f"   RAG:    {'CORRECT' if rag_hit else 'WRONG'} | {rag_results[0]}\n")

    f.write("\n" + "="*60 + "\n")
    f.write("FILES CREATED IN PHASE 2\n")
    f.write("="*60 + "\n")
    f.write("- embeddings.py       (semantic embeddings + FAISS index)\n")
    f.write("- rag_search.py       (RAG search without LLM)\n")
    f.write("- rag_llm.py          (RAG pipeline with Qwen2.5-7B LLM)\n")
    f.write("- evaluation.py       (TF-IDF vs RAG comparison)\n")
    f.write("- faiss_index.bin     (FAISS vector index)\n")
    f.write("- chunks_metadata.pkl (chunks and sources metadata)\n")

print("\n Saved phase2_progress_summary.txt")