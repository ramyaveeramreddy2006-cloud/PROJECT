# A4 — Consistency.AI Doubt Router

Classifies a student's question into `Python basics`, `DSA`, or `Aptitude`, complete with a reproducible Jupyter notebook, CLI helper, and a Render-ready FastAPI web platform.

- **GitHub:** https://github.com/ramyaveeramreddy2006-cloud/PROJECT
- **Demo Account:** `demo@consistency.ai` / `demo1234`
- **AI Tools Disclosure:** Built with assistance from Antigravity / OpenAI Codex for web UI boilerplate, code review, and documentation; dataset evaluation and ML modeling use `scikit-learn` and `pandas`.

## What's Included

- `questions.csv`: 72 labelled student questions (24 per topic).
- `doubt_router.ipynb`: Stratified 75/25 split, TF-IDF + Logistic Regression, confusion matrix, and error analysis.
- `router.py`: Standalone `route(question) -> topic` module and CLI.
- `app.py`: Full FastAPI web app with:
  - **Home** landing page with live metrics
  - **Register / Login / Logout** (SQLite + salted PBKDF2 hashing + HttpOnly session cookies)
  - **Confidence threshold flag** (`< 50%` warns for human mentor review)
  - **Explainability** (top matching keywords/n-grams behind each prediction)
  - **Feedback loop** (👍 / 👎 with topic correction saved to SQLite)
  - **Model Evaluation tab**: confusion matrix, 3 misclassified examples, **Multinomial Naive Bayes vs. Logistic Regression** comparison, and **5-fold stratified cross-validation**
  - **Dataset Explorer**: browse, filter, and search all 72 labelled questions

## Run Locally

```powershell
cd a4-doubt-router
python -m pip install -r requirements.txt

# CLI prediction
python router.py "How do I reverse a linked list?"

# Web app
uvicorn app:app --reload
```

Open `http://127.0.0.1:8000` (API docs at `http://127.0.0.1:8000/docs`).

## Deploy on Render

- **Root Directory:** `a4-doubt-router`
- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `uvicorn app:app --host 0.0.0.0 --port $PORT`

## Honest Limits & Next Steps

The labelled corpus has 72 questions (18 held-out test samples), so single-split accuracy is noisy — which is why the dashboard reports 5-fold cross-validation alongside the held-out split. Next steps: collect anonymized student doubts via the built-in feedback loop, add a second human reviewer, expand the dataset with multi-topic/ambiguous questions, and benchmark sentence embeddings once the corpus is larger.
