import fitz
import os

def extract_text_from_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    return text

folder = r"Financial Reports"
output_folder = r"Extracted Text"

# Create output folder if it doesn't exist
os.makedirs(output_folder, exist_ok=True)

# Loop through all PDFs
for filename in os.listdir(folder):
    if filename.endswith(".pdf"):
        pdf_path = os.path.join(folder, filename)
        print(f"Processing: {filename}")
        
        text = extract_text_from_pdf(pdf_path)
        
        # Save text to .txt file
        output_path = os.path.join(output_folder, filename.replace(".pdf", ".txt"))
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(text)
        
        print(f"✅ Done: {len(text)} characters")

print("\nAll files processed!")