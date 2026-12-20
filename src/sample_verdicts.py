import json, random
import pandas as pd
from retrieve import Retriever

random.seed(42)
SOURCES = [  # (results file, index, k, what to take)
    ("results/faith_chunk300_k3_loose.csv", "chunk300", 3, "sample"),
    ("results/faith_chunk150_k3_strict.csv", "chunk150", 3, "unsupported"),
]

items = []
for path, index, k, mode in SOURCES:
    df = pd.read_csv(path)
    df = df[df.judge_ok & (df.gold_doc != "NONE")]
    claims = [(r.question, c, s, index, k)
              for r in df.itertuples() for c, s in json.loads(r.claims)]
    if mode == "sample":
        claims = random.sample(claims, min(20, len(claims)))
    else:
        claims = [c for c in claims if not c[2]]   # claims the judge marked unsupported
    items += claims
random.shuffle(items)

retrievers, md, check, key = {}, [], [], []
for i, (q, claim, sup, index, k) in enumerate(items, 1):
    if index not in retrievers:
        retrievers[index] = Retriever(index)
    chunks = retrievers[index].search(q, k=k)
    md.append(f"## {i}\n**Question:** {q}\n\n**Claim:** {claim}\n")
    for c in chunks:
        md.append(f"*[{c['doc']} #{c['chunk_id']}]*\n\n{c['text']}\n")
    md.append("\n---\n")
    check.append({"id": i, "claim": claim, "my_verdict": "", "notes": ""})
    key.append({"id": i, "judge_says_supported": sup})

open("results/judge_check.md", "w", encoding="utf-8").write("\n".join(md))
pd.DataFrame(check).to_csv("results/judge_check.csv", index=False)
pd.DataFrame(key).to_csv("results/judge_key.csv", index=False)
print(f"{len(items)} claims written. Do not open judge_key.csv until you are done.")