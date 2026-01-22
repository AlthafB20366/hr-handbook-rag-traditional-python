import faiss
import pickle
import numpy as np
import logging
from sentence_transformers import SentenceTransformer
from pathlib import Path
from src.config import DISTANCE_THRESHOLD

logger = logging.getLogger(__name__)

# Paths
BASE_DIR = Path(__file__).parent.parent
VECTOR_STORE_PATH = BASE_DIR / "vector_store"
FAISS_INDEX_PATH = VECTOR_STORE_PATH / "index.faiss"
METADATA_PATH = VECTOR_STORE_PATH / "metadata.pkl"

# Load embedding model (same one used during indexing)
model = SentenceTransformer("all-MiniLM-L6-v2")


def load_vector_store():
    """
    Load FAISS index and metadata from disk
    """
    index = faiss.read_index(str(FAISS_INDEX_PATH))

    with open(METADATA_PATH, "rb") as f:
        metadata = pickle.load(f)

    return index, metadata


def retrieve(query: str, top_k: int = 4):
    logger.info("Retrieval started for query: %s", query)

    index, metadata = load_vector_store()

    query_embedding = model.encode([query])
    query_embedding = np.array(query_embedding).astype("float32")

    distances, indices = index.search(query_embedding, top_k)

    results = []
    for idx, dist in zip(indices[0], distances[0]):
        if dist > DISTANCE_THRESHOLD:
            continue

        chunk = metadata[idx]
        results.append({
            "section": chunk["section"],
            "content": chunk["content"],
            "distance": dist
        })

    logger.info(
        "Retrieved %d relevant chunks after distance filtering",
        len(results)
    )

    return results



if __name__ == "__main__":
    query = "How many sick leaves do employees get?"
    results = retrieve(query)

    print(f"\n🔍 Query: {query}\n")

    for i, res in enumerate(results, start=1):
        print(f"--- Result {i} ---")
        print(f"Section: {res['section']}")
        print(f"Content: {res['content']}")
        print(f"Distance: {res['distance']}\n")
