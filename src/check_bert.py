# src/check_bert.py
from retrieve import Retriever

r = Retriever("chunk150")
# r = Retriever("chunk300")
hits = r.search("What does BERT stand for?", k=30)
for rank, h in enumerate(hits, 1):
    has = "bidirectional encoder representations" in h["text"].lower()
    if rank <= 3 or has:
        print(rank, h["doc"], f"#{h['chunk_id']}", f"{h['score']:.3f}", "<-- has the answer" if has else "")