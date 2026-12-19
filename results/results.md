# Retrieval results

| Config | Answerable Qs | Hit-rate | MRR |
|---|---|---|---|
| chunk=300, k=3 | 30 | hit-rate@3=0.967 | MRR=0.967 |
| chunk=150, k=3 | 30 | hit-rate@3=0.967 | MRR=0.911 |
| chunk=300, k=5 | 30 | hit-rate@5=1.000 | MRR=0.973 |
| chunk=150, k=5 | 30 | hit-rate@5=0.967 | MRR=0.911 |

Hit is judged at document level (gold document appears in top-k chunks).


index=chunk300 k=3 | answerable=30 | hit-rate@3=0.967 | MRR=0.967

1 misses:
- Which ensemble method builds trees one after another, with each new tree correcting the errors of the previous ones?
    gold: gradient_boosting.txt
    got:  ['decision_tree_learning.txt', 'random_forest.txt', 'random_forest.txt']

index=chunk150 k=3 | answerable=30 | hit-rate@3=0.967 | MRR=0.911

1 misses:
- Which ensemble method builds trees one after another, with each new tree correcting the errors of the previous ones?
    gold: gradient_boosting.txt
    got:  ['decision_tree_learning.txt', 'random_forest.txt', 'random_forest.txt']




index=chunk300 k=5 | answerable=30 | hit-rate@5=1.000 | MRR=0.973

0 misses:



index=chunk150 k=5 | answerable=30 | hit-rate@5=0.967 | MRR=0.911

1 misses:
- Which ensemble method builds trees one after another, with each new tree correcting the errors of the previous ones?
    gold: gradient_boosting.txt
    got:  ['decision_tree_learning.txt', 'random_forest.txt', 'random_forest.txt', 'random_forest.txt', 'decision_tree_learning.txt']