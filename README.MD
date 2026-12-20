# RAG Answer Quality Lab

A small retrieval-augmented question-answering system over 26 Wikipedia articles
on machine learning, plus an evaluation harness that measures **retrieval hit-rate**,
**answer faithfulness** and **refusal behavior**. The harness is the main point of
the project. The RAG system is the thing it tests.

- Full analysis of what failed and why: [WRITEUP.md](WRITEUP.md)
- Retrieval results table: [results/results.md](results/results.md)

## How it works

1. **Chunk** each document into word-based chunks (300 words / 150 words, with overlap).
2. **Embed** the chunks with `sentence-transformers` (`all-MiniLM-L6-v2`), stored as NumPy arrays.
3. **Retrieve** the top-k chunks by cosine similarity.
4. **Generate** an answer with Gemini using a prompt that says "answer only from the context".
5. **Evaluate:**
   - *Hit-rate@k and MRR:* does the gold document appear in the top-k chunks (document-level)?
   - *Faithfulness:* an LLM judge splits each answer into claims and checks each against
     the retrieved chunks. Score = supported claims / total claims.
   - *Refusal rate:* how often the system declines unanswerable questions, and how often it
     wrongly declines answerable ones.

## Models used

| Role | Model |
|---|---|
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (local, free) |
| Answer generation | `gemini-3.5-flash-lite` (Gemini API, free tier) |
| Faithfulness judge | `gemini-3.5-flash-lite` (same model; see limitations in WRITEUP.md) |

## Setup

Requires Python 3.10+ and a free Gemini API key from Google AI Studio.

```powershell
git clone https://github.com/YOUR_USERNAME/rag-quality-lab.git
cd rag-quality-lab
python -m venv .venv
.venv\Scripts\activate          # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
mkdir index results
```

Create a `.env` file in the project root (never commit it):

```
GEMINI_API_KEY=your_key_here
GEN_MODEL=gemini-3.5-flash-lite
JUDGE_MODEL=gemini-3.5-flash-lite
```

Model names and free-tier limits change. If you get a 404 or 429 error, check
which models your key can use (`python src/test_gemini.py`) and update `.env`.

## Run steps

Run these from the project root, in order.

```powershell
# 1. Download the documents (Wikipedia, CC BY-SA); writes data/docs/ and SOURCES.md
python src/fetch_docs.py

# 2. Build the two indexes (the index/ folder is not committed)
python src/index.py 300
python src/index.py 150

# 3. Check the test set is valid (expects 36 rows, 6 unanswerable)
python src/check_testset.py

# 4. Retrieval evaluation (no API calls)
python src/eval.py chunk300 3
python src/eval.py chunk150 3
python src/eval.py chunk300 5
python src/eval.py chunk150 5

# 5. Generation + faithfulness evaluation (uses the Gemini API)
python src/eval_faith.py chunk300 3 strict
python src/eval_faith.py chunk300 5 strict
python src/eval_faith.py chunk150 3 strict
python src/eval_faith.py chunk300 3 loose
```

Try the system on a single question:

```powershell
python src/rag.py "How does a convolutional layer work?"
```

LLM responses are cached in `results/llm_cache.json`, so re-running a command does
not spend API quota again. [If you commit the cache, the generation and judge results
can be reproduced without an API key.] Calls are spaced out to stay under free-tier
rate limits, so a full run takes several minutes.

### Judge hand check

```powershell
python src/sample_verdicts.py   # writes results/judge_check.md and judge_check.csv
# fill in my_verdict (True/False) in judge_check.csv BEFORE opening judge_key.csv
python src/agreement.py
```

## Project layout

```
data/docs/            26 Wikipedia articles (plain text)
data/test_set.csv     36 questions: 30 answerable, 6 unanswerable
src/                  chunking, indexing, retrieval, RAG, evaluation scripts
results/              per-question result CSVs, results.md, judge check files
SOURCES.md            URL and license of every document
WRITEUP.md            what failed and why
requirements.txt      what to install everything is written in this file
```

## Results summary

**Retrieval** (30 answerable questions, document-level hit):

| Config | Hit-rate | MRR |
|---|---|---|
| chunk=300, k=3 | 0.967 | 0.967 |
| chunk=150, k=3 | 0.967 | 0.911 |
| chunk=300, k=5 | 1.000 | 0.973 |
| chunk=150, k=5 | 0.967 | 0.911 |

**Generation:**

| Config | Faithfulness (claims) | Refused unanswerable | False refusals |
|---|---|---|---|
| chunk300, k=3, strict | 53/53 | 6/6 | 2/30 |
| chunk300, k=5, strict | 44/44 | 6/6 | 1/30 |
| chunk150, k=3, strict | 40/41 | 6/6 | 6/30 |
| chunk300, k=3, loose | 79/79 | 6/6 | 1/30 |

Main finding: chunk150 matched chunk300 on hit-rate but had three times the false
refusals, because document-level hit-rate does not show whether the passage that
contains the answer was retrieved. Details, including the failed examples, are in
[WRITEUP.md](WRITEUP.md).

## Limitations

- Only 30 answerable questions, so one question moves a score by 3.3 points.
- Hits are judged at document level, not chunk level.
- The faithfulness judge is the same model as the generator.
- Refusals are detected with a phrase heuristic (see WRITEUP.md, section 5.4).
- Results apply to this document set, embedding model and generator only.

## AI tool usage

I used Claude (Anthropic) to help plan the project, write the code, draft the first
version of the test questions and structure the write-up. It assist me with project but I understand each and every line of code. [I verified the test
questions against the source documents, read every retrieval miss and refusal
myself, and labeled the judge-check claims by hand.] The Gemini API is used inside
the system as the answer generator and judge. See WRITEUP.md, section 8.

## License and attribution

Code: [choose a license, e.g. MIT]. Documents are from Wikipedia, licensed
CC BY-SA 4.0. See SOURCES.md for each article's URL.