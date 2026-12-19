import sys
import pandas as pd
from retrieve import Retriever


def evaluate_retrieval(index_name="chunk300", k=3, test_path="data/test_set.csv"):
    df = pd.read_csv(test_path)
    df = df.dropna(subset=["question", "gold_doc"])
    assert not df.question.str.strip().eq("...").any(), "Placeholder rows in test set"
    r = Retriever(index_name)

    rows = []
    for _, t in df.iterrows():
        if t.gold_doc == "NONE":
            continue                      # unanswerable: no gold doc to find
        hits = r.search(t.question, k=k)
        docs = [h["doc"] for h in hits]
        if t.gold_doc in docs:
            rank = docs.index(t.gold_doc) + 1
        else:
            rank = None
        rows.append({
            "question": t.question,
            "gold_doc": t.gold_doc,
            "retrieved": docs,
            "hit": rank is not None,
            "rank": rank,
            "rr": 1 / rank if rank else 0.0,
        })

    res = pd.DataFrame(rows)
    hit_rate = res.hit.mean()
    mrr = res.rr.mean()
    print(f"index={index_name} k={k} | answerable={len(res)} | "
          f"hit-rate@{k}={hit_rate:.3f} | MRR={mrr:.3f}")
    return res, hit_rate, mrr


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "chunk300"
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    res, _, _ = evaluate_retrieval(name, k)
    misses = res[~res.hit]
    print(f"\n{len(misses)} misses:")
    for _, m in misses.iterrows():
        print(f"- {m.question}\n    gold: {m.gold_doc}\n    got:  {m.retrieved}")
    res.to_csv(f"results/retrieval_{name}_k{k}.csv", index=False)