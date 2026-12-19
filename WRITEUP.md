# Retrieval failures

| Config | Misses | Question | Gold | Got |
|---|---|---|---|---|
| chunk=300, k=3 | 1 | Which ensemble method builds trees one after another, with each new tree correcting the errors of the previous ones? | gradient_boosting.txt | ['decision_tree_learning.txt', 'random_forest.txt', 'random_forest.txt'] |
| chunk=150, k=3 | 1 | Which ensemble method builds trees one after another, with each new tree correcting the errors of the previous ones? | gradient_boosting.txt | ['decision_tree_learning.txt', 'random_forest.txt', 'random_forest.txt'] |
| chunk=300, k=5 | 0 | NA | NA | NA |
| chunk=150, k=5 | 1 | Which ensemble method builds trees one after another, with each new tree correcting the errors of the previous ones? | gradient_boosting.txt | ['decision_tree_learning.txt', 'random_forest.txt', 'random_forest.txt', 'random_forest.txt', 'decision_tree_learning.txt'] |

python src/retrieve.py "What is gradient boosting?"
Loading weights: 100%|████████████████████████████████████████████████████████| 103/103 [00:00<00:00, 1360.85it/s]
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
0.702 | gradient_boosting.txt #0
Gradient boosting is a machine learning technique based on boosting in a functional space, where the target is pseudo-residuals instead of residuals as in traditional boosting. It gives a prediction m ...

0.613 | gradient_boosting.txt #7
ℓ2 penalty on the leaf values can also be used to avoid overfitting. Usage Gradient boosting can be used in the field of learning to rank. The commercial web search engines Yahoo and Yandex use varian ...

0.586 | gradient_boosting.txt #2
with some probabilistic distribution. The goal is to find some function F̂(x) that best approximates the output variable from the values of input variables. This is formalized by introducing some loss ...
