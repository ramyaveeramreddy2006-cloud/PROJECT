"""Small TF-IDF + logistic-regression doubt router."""

from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

DATA_PATH = Path(__file__).with_name("questions.csv")


def train_model(data_path: Path = DATA_PATH) -> Pipeline:
    data = pd.read_csv(data_path)
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True, strip_accents="unicode")),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ])
    model.fit(data["question"], data["topic"])
    return model


_model = None


def route(question: str) -> str:
    """Return Python basics, DSA, or Aptitude for a new student question."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    global _model
    if _model is None:
        _model = train_model()
    return str(_model.predict([question.strip()])[0])


if __name__ == "__main__":
    import sys

    print(route(" ".join(sys.argv[1:]) or "How do I use a Python dictionary?"))
