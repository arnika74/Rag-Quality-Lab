import json, sys
import numpy as np
from sentence_transformers import SentenceTransformer
import os

class Retriever:
    def __init__(self, name="chunk300", model="all-MiniLM-L6-v2"):
        self.vecs = np.load(f"index/{name}_vecs.npy")
        with open(f"index/{name}_chunks.json", encoding="utf-8") as f:
            self.chunks = json.load(f)
        self.model = SentenceTransformer(model)

    def search(self, query, k=3):
        q = self.model.encode([query], normalize_embeddings=True)[0]
        scores = self.vecs @ q                  # cosine similarity (vectors are normalized)
        top = np.argsort(-scores)[:k]
        return [{**self.chunks[i], "score": float(scores[i])} for i in top]

if __name__ == "__main__":
    r = Retriever(os.environ.get("INDEX", "chunk300"))
    for hit in r.search(" ".join(sys.argv[1:]) or "What is dropout?", k=3):
        print(f"{hit['score']:.3f} | {hit['doc']} #{hit['chunk_id']}")
        print(hit["text"][:200], "...\n")