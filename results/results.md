# Retrieval results

| Config | Answerable Qs | Hit-rate | MRR |
|---|---|---|---|
| chunk=300, k=3 | 30 | hit-rate@3=0.967 | MRR=0.967 |
| chunk=150, k=3 | 30 | hit-rate@3=0.967 | MRR=0.911 |
| chunk=300, k=5 | 30 | hit-rate@5=1.000 | MRR=0.973 |
| chunk=150, k=5 | 30 | hit-rate@5=0.967 | MRR=0.911 |

Hit is judged at document level (gold document appears in top-k chunks).

