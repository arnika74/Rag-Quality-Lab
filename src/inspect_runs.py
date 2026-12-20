import pandas as pd
pd.set_option("display.max_colwidth", None)

loose = pd.read_csv("results/faith_chunk300_k3_loose.csv")
print("=== LOOSE: unanswerable questions ===")
for r in loose[loose.gold_doc == "NONE"].itertuples():
    print("Q:", r.question)
    print("A:", r.answer)
    print("CLAIMS:", r.claims, "\n")

c150 = pd.read_csv("results/faith_chunk150_k3_strict.csv")
print("=== CHUNK150: false refusals ===")
print(c150[c150.refused & (c150.gold_doc != "NONE")].question.to_string())