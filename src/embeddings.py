from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import os
import pickle

print("Loading model...")
model = SentenceTransformer("all-MiniLM-L6-v2")
print("Model loaded!")

chunks = []
chunk_sources = []

for filename in os.listdir("Chunks"):
    if filename.endswith("_chunks.txt"):
        filepath = os.path.join("Chunks", filename)
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()
        parts = content.split("--- CHUNK ")
        for part in parts[1:]:
            text = part.split(" ---\n", 1)[-1].strip()
            chunks.append(text)
            chunk_sources.append(filename)

print(f"Total chunks loaded: {len(chunks)}")

if len(chunks) == 0:
    print("No chunks found! Check your Chunks folder.")
else:
    print("Chunks loaded successfully!")
# Create embeddings

print("Creating embeddings (this may take a few minutes)...")
embeddings = model.encode(chunks, show_progress_bar=True)
print(f"Embeddings created: {embeddings.shape}")

# Build FAISS index
print("Building FAISS index...")
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(np.array(embeddings))
print(f"FAISS index built with {index.ntotal} vectors!")

# Save index and metadata
faiss.write_index(index, "faiss_index.bin")
with open("chunks_metadata.pkl", "wb") as f:
    pickle.dump({"chunks": chunks, "sources": chunk_sources}, f)

print("Saved faiss_index.bin and chunks_metadata.pkl")
print("\nPhase 2 Step 1 COMPLETE!")