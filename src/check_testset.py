import os, pandas as pd
df = pd.read_csv("data/test_set.csv")
missing = [d for d in df.gold_doc.unique()
           if d != "NONE" and not os.path.exists(f"data/docs/{d}")]
print(len(df), "rows;", (df.gold_doc == "NONE").sum(), "unanswerable")
print("Missing docs:", missing)
bad = df[df.question.isna() | df.gold_doc.isna()]
print("Bad rows:", len(bad))