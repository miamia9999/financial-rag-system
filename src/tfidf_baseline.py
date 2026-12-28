import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Load all chunks
chunks = []
chunk_sources = []

chunks_folder = r"Chunks"

for filename in os.listdir(chunks_folder):
    if filename.endswith("_chunks.txt"):
        filepath = os.path.join(chunks_folder, filename)
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()
        
        # Split into individual chunks
        parts = content.split("--- CHUNK ")
        for part in parts[1:]:  # skip first empty split
            text = part.split(" ---\n", 1)[-1].strip()
            chunks.append(text)
            chunk_sources.append(filename)

print(f"Total chunks loaded: {len(chunks)}")

# Build TF-IDF index
print("Building TF-IDF index...")
vectorizer = TfidfVectorizer(max_features=10000, stop_words="english")
tfidf_matrix = vectorizer.fit_transform(chunks)
print("✅ TF-IDF index built!")

# Test with a sample query
def search(query, top_k=3):
    query_vec = vectorizer.transform([query])
    scores = cosine_similarity(query_vec, tfidf_matrix).flatten()
    top_indices = np.argsort(scores)[::-1][:top_k]
    
    print(f"\n Query: '{query}'")
    print("-" * 50)
    for i, idx in enumerate(top_indices):
        print(f"Result {i+1} | Score: {scores[idx]:.4f} | Source: {chunk_sources[idx]}")
        print(chunks[idx][:300])
        print()

# Try some test queries
search("net revenue 2024")
search("total assets")
search("dividend per share")