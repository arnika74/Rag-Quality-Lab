## Retrieval failure: gradient boosting

**Question:** "Which ensemble method builds trees one after another, with each new tree correcting the errors of the previous ones?"
**Gold:** gradient_boosting.txt. **Retrieved (k=3):** decision_tree_learning, random_forest, random_forest.

**Why (hypothesis, tested):** the question never says "boosting". Retrieval matched the general idea of
a tree ensemble, so the more general articles ranked higher. When I asked "What is gradient boosting?"
the correct document ranked first (0.702), so the document is retrievable and the weakness is
descriptive, topic-less queries.

**Config comparison:** only chunk300 with k=5 found the document (at rank 5). Since this is one question
out of 30, I can't conclude that chunk size matters.

**Limitation:** a hit means the right document came back, not that the chunk with the answer did.



<!-- 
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
with some probabilistic distribution. The goal is to find some function F̂(x) that best approximates the output variable from the values of input variables. This is formalized by introducing some loss ... -->


chunk300_k3_strict (gen model: gemini-3.5-flash-lite, judge: gemini-3.5-flash-lite) ===
faithfulness (claims supported / total): 53/53 = 1.000
answers fully supported: 1.000 (28 judged, 0 judge failures)
refusal rate on unanswerable: 1.000 (6/6)
false refusal rate on answerable: 0.067 (2/30)


=== chunk300_k5_strict (gen model: gemini-3.5-flash-lite, judge: gemini-3.5-flash-lite) ===
faithfulness (claims supported / total): 44/44 = 1.000
answers fully supported: 1.000 (29 judged, 0 judge failures)
refusal rate on unanswerable: 1.000 (6/6)
false refusal rate on answerable: 0.033 (1/30)

=== chunk150_k3_strict (gen model: gemini-3.5-flash-lite, judge: gemini-3.5-flash-lite) ===
faithfulness (claims supported / total): 40/41 = 0.976
answers fully supported: 0.958 (24 judged, 0 judge failures)
refusal rate on unanswerable: 1.000 (6/6)
false refusal rate on answerable: 0.200 (6/30)

=== chunk300_k3_loose (gen model: gemini-3.5-flash-lite, judge: gemini-3.5-flash-lite) ===
faithfulness (claims supported / total): 90/90 = 1.000
answers fully supported: 1.000 (36 judged, 0 judge failures)
refusal rate on unanswerable: 0.000 (0/6)
false refusal rate on answerable: 0.000 (0/30)