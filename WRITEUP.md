# RAG Answer Quality Lab: Write-up

## 1. What I built
A small RAG question-answering system over 26 Wikipedia articles on machine
learning, plus an evaluation harness that measures retrieval hit-rate,
answer faithfulness and refusal behavior.

- Documents: 26 Wikipedia articles (CC BY-SA), listed in SOURCES.md
- Chunking: word-based, 300 words (overlap 50) and 150 words (overlap 25)
- Embeddings: sentence-transformers all-MiniLM-L6-v2, cosine similarity (NumPy)
- Generator: gemini-3.5-flash-lite, temperature 0, strict "answer only from context" prompt
- Judge: [gemini-3.5-flash / same model], claim-by-claim
- Test set: 36 questions (30 answerable, 6 unanswerable), written by [me / drafted by an AI assistant
  and verified by me against the source documents]

## 2. How the metrics work
- **Hit-rate@k:** share of answerable questions where the gold document appears in the top-k chunks.
- **MRR:** average of 1/rank of the gold document (0 if missing).
- **Faithfulness:** the judge splits each non-refused answer into claims and marks each as supported by
  the retrieved chunks or not. Score = supported claims / total claims.
- **Refusal rate:** share of unanswerable questions where the system said it didn't know.
- **False refusal rate:** share of answerable questions where it refused anyway.

## 4. Results

### Retrieval
(paste your table from results/results.md)

| Config | Answerable Qs | Hit-rate | MRR |
|---|---|---|---|
| chunk=300, k=3 | 30 | hit-rate@3=0.967 | MRR=0.967 |
| chunk=150, k=3 | 30 | hit-rate@3=0.967 | MRR=0.911 |
| chunk=300, k=5 | 30 | hit-rate@5=1.000 | MRR=0.973 |
| chunk=150, k=5 | 30 | hit-rate@5=0.967 | MRR=0.911 |

Hit is judged at document level (gold document appears in top-k chunks).


### Generation
| Config | Faithfulness (claims) | Fully supported answers | Refusal (unanswerable) | False refusal (answerable) |
|---|---|---|---|---|
| chunk300, k=3, strict | 53/53 = 1.000 | 28/28 | 6/6 | 2/30 |
| chunk300, k=5, strict | 44/44 = 1.000 | 29/29 | 6/6 | 1/30 |
| chunk150, k=3, strict | 40/41 = 0.976 | 23/24 | 6/6 | 6/30 |
| chunk300, k=3, loose | 79/79 = 1.000 | 30/30 | 6/6 | [0/30 or 1/30, after your check] |

[One or two sentences: what changed between rows, and whether the difference is large
enough to trust. With 30 questions, one question is 3.3 points.]

## 5. What failed and why

### 5.1 Gradient boosting (retrieval miss)
**Question:** "Which ensemble method builds trees one after another, with each new tree correcting the errors of the previous ones?"
**Gold:** gradient_boosting.txt. **Retrieved (k=3):** decision_tree_learning, random_forest, random_forest.

**Why (hypothesis, tested):** the question never says "boosting". Retrieval matched the general idea of
a tree ensemble, so the more general articles ranked higher. When I asked "What is gradient boosting?"
the correct document ranked first (0.702), so the document is retrievable and the weakness is
descriptive, topic-less queries.

**Config comparison:** only chunk300 with k=5 found the document (at rank 5). Since this is one question
out of 30, I can't conclude that chunk size matters.

**Limitation:** a hit means the right document came back, not that the chunk with the answer did.

### 5.2 K-means workflow: a retrieval "hit" that still failed

**Question:** "What is the workflow of k-means clustering?"
**Gold:** k_means_clustering.txt. **Config:** chunk300, k=3, strict prompt.

**What happened:** the right document was retrieved, so my hit-rate metric counted
this as a hit. But the system answered "I don't know based on the provided
documents."

**Why:** the top 3 chunks were all from the k-means article but none described the
algorithm's steps. They were #23 (0.702, software libraries that implement k-means),
#11 (0.671, discussion of drawbacks) and #0 (0.643, the introduction). The chunks
that mention the "update step" were #2 (rank 5, 0.632), #5 (rank 6, 0.630), #4
(rank 14, 0.569) and #9 (rank 15, 0.563). The best one missed the top 3 by two
places, and the score gap was small (0.632 vs 0.643 for rank 3). The query wording
("workflow") matched chunks about usage and discussion more closely than the
passage describing the procedure, so the generator had no steps in its context and
refused, which is the behavior the strict prompt asks for.

**What this shows:**
- Document-level hit-rate overstated retrieval quality here. The right article
  came back, but not the right passage.
- The failure is in retrieval, not generation. With k=5, the chunk at rank 5 would
  have been included, and the k=5 run had one fewer false refusal than k=3
  (1 vs 2 of 30).
- The refusal itself was correct given the context. The strict prompt turned a
  retrieval miss into a safe non-answer instead of a made-up one.

**Possible fixes (not tested):** rewrite the query before retrieval (e.g. "steps of
the k-means algorithm: assignment and update"), use a larger k, or measure hit-rate
at chunk level so that this failure shows up in the metric.

### 5.3 Same hit-rate, more false refusals: chunk150 vs chunk300

At k=3 both chunk sizes had hit-rate 0.967, but chunk150 refused 6 answerable
questions against 2 for chunk300. Example: "What does BERT stand for?"
At chunk150 the only chunk that spells out the name (#0, the article's first
sentence) ranked 8th (score 0.481). The top 3 were other BERT chunks (prompting,
model sizes, distribution shift) with scores 0.513-0.548. The retriever matched
the topic ("BERT") rather than the passage containing the answer, so the generator
had no answer in its context and refused. At chunk300 the same chunk ranked 2nd.

Lesson: document-level hit-rate hides this failure. A "hit" only shows the right
article came back, not the right passage.

### 5.4 The refusal detector was wrong twice

The loose prompt first scored 0/6 refusals on unanswerable questions, but reading the
answers showed all six were correct refusals worded as "there is no mention of ...".
My detector only matched the strict prompt's exact sentence (false negative). After I
widened it to a phrase list, it flagged a correct answer about pooling because it
contained "do not provide" (false positive). I added a length limit (under 350 characters),
since real refusals are short. Final loose-prompt refusal rate: 6/6. Faithfulness
for the loose prompt had been inflated (90/90) because refusals were judged as
supported claims; excluding them gives 79/79 over 30 answers.
The loose prompt's answer to the gradient boosting question was a long refusal
("there is no mention of an ensemble method that builds trees one after another...")
that my length rule did not catch, so I checked it by hand and count it as a false
refusal (1/30). A keyword detector with a length limit can fail in both directions;
[I changed it to look only at the start of the answer / I report this case manually].The detector is still a heuristic, so I read every flagged answer by hand.

## 6. How reliable is the judge?
- Self-judge faithfulness: [1.000]; separate judge: [ ]
- I checked [20] verdicts by hand and agreed with the judge on [20/20].
- Disagreements: 1 

- **Judge:** gemini-3.5-flash-lite, the same model that generated the answers, so it
  may be lenient toward its own output. Gemini 3.6 Flash was limited to 20 requests
  per day, so I could not use it as the main judge.
- **Hand check:** I read 21 claims against the retrieved chunks (20 sampled at random
  from the loose-prompt answers, plus [1] claim the judge marked unsupported in the
  chunk150 run) and recorded my own verdicts before looking at the judge's. I agreed
  on 21 of 21. [I marked N claims supported and M unsupported.]
- **Disagreements:** none. [Describe the one unsupported claim: what it said and why
  the chunks did not support it.]
- **Limits of this check:** 21 claims is too few to estimate the judge's error rate;
  it only shows it made no errors on this sample. Almost all claims were supported, so
  the check tests leniency much better than strictness. A judge from the same model
  family as the generator may share its blind spots, and the verdicts are mine, so
  they are only as reliable as my own reading.

## 7. Limitations
- Only 30 answerable questions, so differences of one question are not conclusive.
- Hits are judged at document level, not chunk level.
- Faithfulness checks support, not correctness. An answer can be supported by a chunk
  and still be wrong or incomplete.
- Questions are about well-known Wikipedia topics, so a model could answer some of them
  from memory. The strict prompt and refusal checks reduce, but do not remove, this concern.
- One embedding model and one generator; results may not transfer.

## 8. AI tool usage
- Claude (Anthropic) assisted with: project plan, code for chunking, indexing, retrieval,
  RAG and evaluation scripts, and the first draft of the test questions.
- I verified: [test questions against the source documents, all misses by reading the chunks,
  X judge verdicts by hand]. I labelled the claims by hand.
- Gemini API ( gemini-3.5-flash-lite ) is used inside the system as generator and judge.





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





python src/retrieve.py "What does BERT stand for?"
Loading weights: 100%|████████████████████████████████████████████████████████| 103/103 [00:00<00:00, 1662.91it/s]
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
0.539 | bert_language_model.txt #7
models in general do not work effectively without the right side, thus being difficult to prompt. As an illustrative example, if one wishes to use BERT to continue a sentence fragment "Today, I went t ...

0.491 | bert_language_model.txt #0
Bidirectional encoder representations from transformers (BERT) is a language model introduced in October 2018 by researchers at Google. It learns to represent text as a sequence of vectors using self- ...

0.487 | bert_language_model.txt #3
example, BERTBASE is written as 12L/768H, BERTLARGE as 24L/1024H, and BERTTINY as 2L/128H. Training Pre-training BERT was pre-trained simultaneously on two tasks: Masked language modeling (MLM): In th ...





 $env:INDEX="chunk150"
>> python src/retrieve.py "What does BERT stand for?"
>> $env:INDEX="chunk300"
Loading weights: 100%|█████████████████████████████████████████████████████████| 103/103 [00:00<00:00, 554.87it/s]
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
0.548 | bert_language_model.txt #14
models in general do not work effectively without the right side, thus being difficult to prompt. As an illustrative example, if one wishes to use BERT to continue a sentence fragment "Today, I went t ...

0.520 | bert_language_model.txt #1
learned by BERT. BERT was originally implemented in the English language at two model sizes, BERTBASE (110 million parameters) and BERTLARGE (340 million parameters). Both were trained on the Toronto  ...

0.513 | bert_language_model.txt #8
arises when the distribution of inputs seen during training differs significantly from the distribution encountered during inference. A trained BERT model might be applied to word representation (like ...