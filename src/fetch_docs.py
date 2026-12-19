import os, re
import wikipediaapi

TITLES = [
    "Convolutional neural network", "Recurrent neural network",
    "Long short-term memory", "Transformer (deep learning architecture)",
    "Support vector machine", "Random forest", "Decision tree learning",
    "Gradient descent", "Backpropagation", "K-means clustering",
    "K-nearest neighbors algorithm", "Naive Bayes classifier",
    "Logistic regression", "Linear regression", "Principal component analysis",
    "Reinforcement learning", "Generative adversarial network", "Autoencoder",
    "Overfitting", "Regularization (mathematics)", "Batch normalization",
    "Attention (machine learning)", "Word2vec", "BERT (language model)",
    "Gradient boosting", "Dropout (neural networks)",
]

wiki = wikipediaapi.Wikipedia(
    user_agent="rag-quality-lab/1.0 (replace-with-your-email@example.com)",
    language="en",
)

os.makedirs("data/docs", exist_ok=True)
sources = []
for title in TITLES:
    page = wiki.page(title)
    if not page.exists():
        print(f"MISSING: {title}")
        continue
    slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")
    with open(f"data/docs/{slug}.txt", "w", encoding="utf-8") as f:
        f.write(page.text)
    words = len(page.text.split())
    sources.append(f"- `{slug}.txt`: {page.fullurl} ({words} words)")
    print(f"OK: {slug} ({words} words)")

with open("SOURCES.md", "w", encoding="utf-8") as f:
    f.write("# Sources\n\nAll documents are from Wikipedia, licensed CC BY-SA 4.0.\n\n")
    f.write("\n".join(sources))