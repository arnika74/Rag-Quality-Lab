import os

def chunk_words(text, size=300, overlap=50):
    """Split text into chunks of `size` words, overlapping by `overlap` words."""
    words = text.split()
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        piece = words[start:start + size]
        if len(piece) < 30:          # skip tiny leftovers
            break
        chunks.append(" ".join(piece))
    return chunks

def load_chunks(doc_dir="data/docs", size=300, overlap=50):
    """Return a list of dicts: {doc, chunk_id, text}."""
    out = []
    for fname in sorted(os.listdir(doc_dir)):
        if not fname.endswith(".txt"):
            continue
        with open(os.path.join(doc_dir, fname), encoding="utf-8") as f:
            text = f.read()
        for i, c in enumerate(chunk_words(text, size, overlap)):
            out.append({"doc": fname, "chunk_id": i, "text": c})
    return out

if __name__ == "__main__":
    chunks = load_chunks()
    print(f"{len(chunks)} chunks from {len({c['doc'] for c in chunks})} documents")
    print(chunks[0]["text"][:300])