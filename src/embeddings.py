import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from pathlib import Path
import pickle

from ingest import extract_text, clean_text, split_into_sections, section_based_chunking

# Paths
BASE_DIR = Path(__file__).parent.parent
VECTOR_STORE_PATH = BASE_DIR / "vector_store"
VECTOR_STORE_PATH.mkdir(exist_ok=True)

FAISS_INDEX_PATH = VECTOR_STORE_PATH / "index.faiss"
METADATA_PATH = VECTOR_STORE_PATH / "metadata.pkl"

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


def build_vector_store():
    # Step 1: Load and chunk document
    pdf_path = BASE_DIR / "data" / "hr_handbook.pdf"
    raw_text = extract_text(pdf_path)
    cleaned_text = clean_text(raw_text)

    sections = split_into_sections(cleaned_text)
    chunks = section_based_chunking(sections)


    texts = [chunk["content"] for chunk in chunks]

    # Step 2: Generate embeddings
    embeddings = model.encode(texts, show_progress_bar=True)
    embeddings = np.array(embeddings).astype("float32")

    # Step 3: Create FAISS index
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    # Step 4: Save index and metadata
    faiss.write_index(index, str(FAISS_INDEX_PATH))

    with open(METADATA_PATH, "wb") as f:
        pickle.dump(chunks, f)

    print("✅ Vector store built successfully")
    print(f"📦 Total chunks stored: {len(chunks)}")
    print(f"📐 Embedding dimension: {dimension}")


if __name__ == "__main__":
    build_vector_store()
