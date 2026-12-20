import pandas as pd
c = pd.read_csv("results/judge_check.csv")
k = pd.read_csv("results/judge_key.csv")
d = c.merge(k, on="id")
d["mine"] = d.my_verdict.astype(str).str.strip().str.lower().map({"true": True, "false": False})
assert d.mine.notna().all(), "Fill every my_verdict with True or False"
agree = d.mine == d.judge_says_supported
print(f"Agreement: {agree.sum()}/{len(d)} = {agree.mean():.2f}")
print(d[~agree][["id", "claim", "mine", "judge_says_supported", "notes"]].to_string())