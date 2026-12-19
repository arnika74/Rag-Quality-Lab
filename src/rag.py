import os, sys, json, time, hashlib
from dotenv import load_dotenv
from google import genai
from google.genai import types
from retrieve import Retriever

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
GEN_MODEL = os.getenv("GEN_MODEL", "gemini-3.5-flash-lite")

CACHE_PATH = "results/llm_cache.json"
# MIN_GAP_SECONDS = 4          # pause between real API calls (free-tier rate limits)
# _last_call = 0.0
_last_call = {}
def gap_for(model):
    if "flash-lite" in model:
        return 5                      # limit 15 RPM -> 4s minimum, 5s for safety
    return 13  

os.makedirs("results", exist_ok=True)
_cache = {}
if os.path.exists(CACHE_PATH):
    with open(CACHE_PATH, encoding="utf-8") as f:
        _cache = json.load(f)

STRICT = """You answer questions using ONLY the context below.
If the context does not contain the answer, reply exactly: I don't know based on the provided documents.
Do not use outside knowledge. Keep the answer to 1-3 sentences.

Context:
{context}

Question: {question}
Answer:"""

LOOSE = """Answer the question. Here is some context that may help.

Context:
{context}

Question: {question}
Answer:"""

PROMPTS = {"strict": STRICT, "loose": LOOSE}


def call_llm(prompt, model=None, retries=5):
    """Call Gemini with caching, spacing between calls, and retry on errors."""
    model = model or GEN_MODEL
    key = hashlib.sha256((model + "||" + prompt).encode()).hexdigest()
    if key in _cache:
        return _cache[key]

    for attempt in range(retries):
        wait = gap_for(model) - (time.time() - _last_call.get(model, 0))
        if wait > 0:
            time.sleep(wait)
        try:
            _last_call[model] = time.time()
            resp = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0),
            )
            text = (resp.text or "").strip()
            _cache[key] = text
            with open(CACHE_PATH, "w", encoding="utf-8") as f:
                json.dump(_cache, f)
            return text
        except Exception as e:
            msg = str(e)
            if "404" in msg or "NOT_FOUND" in msg or "API key" in msg:
                raise RuntimeError(f"Non-retryable error: {msg}")
            if "429" in msg and attempt >= 2:
                raise RuntimeError("Quota still exhausted. Check the daily limit, "
                                   "or wait and re-run. Progress is cached.")
            delay = 65 if "429" in msg else 10 * (attempt + 1)
            print(f"API error ({msg[:100]}); retrying in {delay}s...")
            time.sleep(delay)
    raise RuntimeError("LLM call failed after retries")


def format_context(chunks):
    return "\n\n".join(f"[{c['doc']} #{c['chunk_id']}]\n{c['text']}" for c in chunks)


def answer(question, retriever, k=3, prompt_style="strict"):
    chunks = retriever.search(question, k=k)
    prompt = PROMPTS[prompt_style].format(context=format_context(chunks), question=question)
    return {"question": question, "answer": call_llm(prompt), "chunks": chunks}


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "How does a convolutional layer work?"
    r = Retriever("chunk300")
    out = answer(q, r, k=3)
    print("ANSWER:", out["answer"])
    print("\nSOURCES:")
    for c in out["chunks"]:
        print(f"  {c['score']:.3f} | {c['doc']} #{c['chunk_id']}")