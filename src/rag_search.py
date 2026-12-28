from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle

# Load model và index
print("Loading...")
model = SentenceTransformer("all-MiniLM-L6-v2")
index = faiss.read_index("faiss_index.bin")
with open("chunks_metadata.pkl", "rb") as f:
    metadata = pickle.load(f)

chunks = metadata["chunks"]
sources = metadata["sources"]
print(f"Loaded {index.ntotal} vectors!")

def search(query, top_k=3):
    query_vec = model.encode([query])
    distances, indices = index.search(np.array(query_vec), top_k)
    
    print(f"\nQuery: '{query}'")
    print("-" * 50)
    for i, idx in enumerate(indices[0]):
        print(f"Result {i+1} | Distance: {distances[0][i]:.4f} | Source: {sources[idx]}")
        print(chunks[idx][:300])
        print()

# Test queries
search("net revenue 2024")
search("total assets")
search("dividend per share")