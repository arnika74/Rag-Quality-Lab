import sys
from retrieve import Retriever

index, question, phrase = sys.argv[1], sys.argv[2], sys.argv[3].lower()
r = Retriever(index)
for rank, h in enumerate(r.search(question, k=40), 1):
    has = phrase in h["text"].lower()
    if rank <= 3 or has:
        print(rank, h["doc"], f"#{h['chunk_id']}", f"{h['score']:.3f}", "<-- has the phrase" if has else "")