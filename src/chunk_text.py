import os

def chunk_text(text, chunk_size=500, overlap=50):
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i:i+chunk_size])
        chunks.append(chunk)
        i += chunk_size - overlap
    return chunks

input_folder = r"Extracted Text"
output_folder = r"Chunks"
os.makedirs(output_folder, exist_ok=True)

for filename in os.listdir(input_folder):
    if filename.endswith(".txt"):
        input_path = os.path.join(input_folder, filename)
        
        with open(input_path, "r", encoding="utf-8") as f:
            text = f.read()
        
        chunks = chunk_text(text)
        
        # Save chunks to file
        output_path = os.path.join(output_folder, filename.replace(".txt", "_chunks.txt"))
        with open(output_path, "w", encoding="utf-8") as f:
            for i, chunk in enumerate(chunks):
                f.write(f"--- CHUNK {i+1} ---\n{chunk}\n\n")
        
        print(f"✅ {filename}: {len(chunks)} chunks")

print("\nAll files chunked!")