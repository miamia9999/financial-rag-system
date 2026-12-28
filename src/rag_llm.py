from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle
import os
from huggingface_hub import InferenceClient

HF_TOKEN = os.getenv("HF_TOKEN")
if not HF_TOKEN:
    raise ValueError("Please set the HF_TOKEN environment variable.")

client = InferenceClient(api_key=HF_TOKEN)

# Load model và index
print("Loading...")
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
index = faiss.read_index("faiss_index.bin")
with open("chunks_metadata.pkl", "rb") as f:
    metadata = pickle.load(f)

chunks = metadata["chunks"]
sources = metadata["sources"]
print("Ready!")

def ask(question, top_k=3):
    # Step 1: Tìm chunks liên quan
    query_vec = embedding_model.encode([question])
    distances, indices = index.search(np.array(query_vec), top_k)
    
    context = ""
    for i, idx in enumerate(indices[0]):
        context += f"[Source: {sources[idx]}]\n{chunks[idx]}\n\n"
    
    # Step 2: Gửi cho LLM trả lời
    prompt = f"""You are a financial analyst assistant.

Answer the question based only on the context below.
Give a direct and concise answer.
Do not explain your reasoning.

Context:
{context}

Question: {question}

/no_think

Answer:"""

    response = client.chat_completion(
        messages=[{"role": "user", "content": prompt}],
        model="Qwen/Qwen3-8B",
        max_tokens=500,
    )
    
    answer = response.choices[0].message.content
    retrieved_sources = [sources[idx] for idx in indices[0]]


    return answer, retrieved_sources
