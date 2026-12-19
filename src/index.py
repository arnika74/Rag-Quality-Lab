import json, sys
import numpy as np
from sentence_transformers import SentenceTransformer
from chunk import load_chunks
# import os

MODEL = "all-MiniLM-L6-v2"

def build(size=300, overlap=50, name=None):
    # os.makedirs("index", exist_ok=True)
    name = name or f"chunk{size}"
    chunks = load_chunks(size=size, overlap=overlap)
    model = SentenceTransformer(MODEL)
    vecs = model.encode([c["text"] for c in chunks],
                        normalize_embeddings=True, show_progress_bar=True)
    np.save(f"index/{name}_vecs.npy", vecs)
    with open(f"index/{name}_chunks.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f)
    print(f"Saved {len(chunks)} chunks to index/{name}_*")

if __name__ == "__main__":
    size = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    build(size=size, overlap=size // 6)