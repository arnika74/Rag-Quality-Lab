# Retrieval failures

| Config | Misses | Question | Gold | Got |
|---|---|---|---|---|
| chunk=300, k=3 | 1 | Which ensemble method builds trees one after another, with each new tree correcting the errors of the previous ones? | gradient_boosting.txt | ['decision_tree_learning.txt', 'random_forest.txt', 'random_forest.txt'] |
| chunk=150, k=3 | 1 | Which ensemble method builds trees one after another, with each new tree correcting the errors of the previous ones? | gradient_boosting.txt | ['decision_tree_learning.txt', 'random_forest.txt', 'random_forest.txt'] |
| chunk=300, k=5 | 0 | NA | NA | NA |
| chunk=150, k=5 | 1 | Which ensemble method builds trees one after another, with each new tree correcting the errors of the previous ones? | gradient_boosting.txt | ['decision_tree_learning.txt', 'random_forest.txt', 'random_forest.txt', 'random_forest.txt', 'decision_tree_learning.txt'] |

