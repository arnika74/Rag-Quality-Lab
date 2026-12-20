import sys, os, json
import pandas as pd
from retrieve import Retriever
from rag import answer, call_llm, format_context

JUDGE_MODEL = os.getenv("JUDGE_MODEL") or None     # None -> uses GEN_MODEL
REFUSAL_PHRASES = ["i don't know based on the provided documents",
                   "no mention of", "does not mention", "not mentioned",
                   "does not specify", "does not provide", "not provide",
                   "cannot be determined", "not contain"]

def is_refusal(ans):
    a = ans.lower().replace("\u2019", "'")
    return any(p in a for p in REFUSAL_PHRASES)

JUDGE_PROMPT = """You are checking whether an answer is supported by the given context.

Step 1: Split the answer into separate factual claims.
Step 2: For each claim, decide whether the context states or clearly implies it.
Use ONLY the context, never your own knowledge. If the context does not support the claim, mark it unsupported.

Return ONLY JSON, with no extra text, in exactly this format:
{{"claims": [{{"claim": "...", "supported": true}}]}}

Context:
{context}

Answer:
{answer}
"""


def judge(ans, chunks):
    raw = call_llm(JUDGE_PROMPT.format(context=format_context(chunks), answer=ans),
                   model=JUDGE_MODEL)
    try:
        data = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
        return [(c["claim"], bool(c["supported"])) for c in data["claims"]]
    except Exception:
        return None


def run(index_name="chunk300", k=3, style="strict", test_path="data/test_set.csv"):
    df = pd.read_csv(test_path).dropna(subset=["question", "gold_doc"])
    r = Retriever(index_name)
    rows = []
    for i, t in enumerate(df.itertuples(), 1):
        out = answer(t.question, r, k=k, prompt_style=style)
        ans = out["answer"]
        refused = is_refusal(ans)
        row = {"question": t.question, "gold_doc": t.gold_doc, "answer": ans,
               "refused": refused, "n_claims": 0, "n_supported": 0,
               "judge_ok": False, "claims": ""}
        if not refused and ans:
            claims = judge(ans, out["chunks"])
            if claims:
                row.update(n_claims=len(claims), n_supported=sum(s for _, s in claims),
                           judge_ok=True, claims=json.dumps(claims))
        rows.append(row)
        print(f"[{i}/{len(df)}] refused={refused} {t.question[:60]}")

    res = pd.DataFrame(rows)
    tag = f"{index_name}_k{k}_{style}"
    res.to_csv(f"results/faith_{tag}.csv", index=False)

    scored = res[res.judge_ok]
    unans = res[res.gold_doc == "NONE"]
    ansable = res[res.gold_doc != "NONE"]
    print(f"\n=== {tag} (gen model: {os.getenv('GEN_MODEL')}, judge: {JUDGE_MODEL or 'same'}) ===")
    print(f"faithfulness (claims supported / total): "
          f"{scored.n_supported.sum()}/{scored.n_claims.sum()} = "
          f"{scored.n_supported.sum() / max(scored.n_claims.sum(), 1):.3f}")
    print(f"answers fully supported: {(scored.n_supported == scored.n_claims).mean():.3f} "
          f"({len(scored)} judged, {(~res.judge_ok & ~res.refused).sum()} judge failures)")
    print(f"refusal rate on unanswerable: {unans.refused.mean():.3f} ({int(unans.refused.sum())}/{len(unans)})")
    print(f"false refusal rate on answerable: {ansable.refused.mean():.3f} ({int(ansable.refused.sum())}/{len(ansable)})")
    print("answerable questions flagged as refused:")
    for q in ansable[ansable.refused].question:
        print("  -", q)


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "chunk300"
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    style = sys.argv[3] if len(sys.argv) > 3 else "strict"
    run(name, k, style)