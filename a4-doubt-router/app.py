"""Consistency.AI Doubt Router (A4) — Production-style FastAPI web app.

Features:
- Home landing page with live project overview & metrics
- User authentication (Register, Login, Logout) with SQLite + salted SHA-256 + HttpOnly session cookies
- Protected Dashboard with:
  - Interactive Doubt Router (TF-IDF + Logistic Regression) with probability bars
  - Per-user routing history saved in SQLite
  - Model Evaluation view (reproducible 75/25 stratified split accuracy, confusion matrix, error analysis)
  - Dataset Explorer (all 72 labelled questions from questions.csv with filter & search)
"""

from __future__ import annotations

import hashlib
import os
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import pandas as pd
from fastapi import Cookie, Depends, FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

from router import DATA_PATH, train_model

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = Path(os.environ.get("DOUBT_ROUTER_DB", str(BASE_DIR / "doubt_router.db")))
SESSION_COOKIE = "cai_session"

app = FastAPI(title="Consistency.AI Doubt Router", version="2.0.0")
_model = train_model(DATA_PATH)
_df = pd.read_csv(DATA_PATH)


def _compute_evaluation() -> dict[str, object]:
    """Compute held-out 75/25 stratified split metrics matching doubt_router.ipynb."""
    X_train, X_test, y_train, y_test = train_test_split(
        _df["question"],
        _df["topic"],
        test_size=0.25,
        random_state=42,
        stratify=_df["topic"],
    )
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import precision_recall_fscore_support
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.pipeline import Pipeline

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = {
        "Logistic Regression (1-2 n-gram TF-IDF)": Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True, strip_accents="unicode")),
                ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
            ]
        ),
        "Multinomial Naive Bayes (1-gram TF-IDF)": Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 1), lowercase=True, strip_accents="unicode")),
                ("classifier", MultinomialNB()),
            ]
        ),
    }

    comparison = []
    primary_preds = None
    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        p = pipe.predict(X_test)
        if primary_preds is None:
            primary_preds = p
        prec, rec, f1, _ = precision_recall_fscore_support(y_test, p, average="macro", zero_division=0)
        cv_scores = cross_val_score(pipe, _df["question"], _df["topic"], cv=cv, scoring="accuracy")
        comparison.append(
            {
                "model": name,
                "accuracy_pct": round(float(accuracy_score(y_test, p)) * 100, 1),
                "precision_pct": round(float(prec) * 100, 1),
                "recall_pct": round(float(rec) * 100, 1),
                "f1_pct": round(float(f1) * 100, 1),
                "cv_mean_pct": round(float(cv_scores.mean()) * 100, 1),
                "cv_std_pct": round(float(cv_scores.std()) * 100, 1),
            }
        )

    preds = primary_preds
    labels = sorted(_df["topic"].unique().tolist())
    cm = confusion_matrix(y_test, preds, labels=labels).tolist()
    acc = round(float(accuracy_score(y_test, preds)), 3)
    correct = int((preds == y_test.values).sum())
    total = int(len(y_test))

    mistakes = []
    for q, actual, pred in zip(X_test.tolist(), y_test.tolist(), preds.tolist()):
        if actual != pred and len(mistakes) < 3:
            mistakes.append({"question": q, "actual": actual, "predicted": pred})

    return {
        "labels": labels,
        "confusion_matrix": cm,
        "accuracy": acc,
        "accuracy_pct": round(acc * 100, 1),
        "correct": correct,
        "total_test": total,
        "total_dataset": int(len(_df)),
        "per_class": _df["topic"].value_counts().sort_index().to_dict(),
        "mistakes": mistakes,
        "comparison": comparison,
    }


_EVAL = _compute_evaluation()


@contextmanager
def get_conn() -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    with get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                token TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                question TEXT NOT NULL,
                topic TEXT NOT NULL,
                confidence REAL NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE SET NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                history_id INTEGER,
                user_id INTEGER,
                is_correct INTEGER NOT NULL,
                corrected_topic TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (history_id) REFERENCES history(id) ON DELETE SET NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE SET NULL
            )
            """
        )


def hash_password(password: str, salt: str | None = None) -> str:
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000).hex()
    return f"{salt}${digest}"


def verify_password(password: str, stored: str) -> bool:
    try:
        salt, _ = stored.split("$", 1)
    except ValueError:
        return False
    return secrets.compare_digest(hash_password(password, salt), stored)


def seed_demo_user() -> None:
    with get_conn() as conn:
        existing = conn.execute("SELECT id FROM users WHERE email = ?", ("demo@consistency.ai",)).fetchone()
        if not existing:
            conn.execute(
                "INSERT INTO users (name, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
                (
                    "Demo Reviewer",
                    "demo@consistency.ai",
                    hash_password("demo1234"),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )


init_db()
seed_demo_user()


def get_current_user(session_token: str | None = Cookie(default=None, alias=SESSION_COOKIE)) -> dict | None:
    if not session_token:
        return None
    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT u.id, u.name, u.email
            FROM sessions s
            JOIN users u ON s.user_id = u.id
            WHERE s.token = ?
            """,
            (session_token,),
        ).fetchone()
    return dict(row) if row else None


class AuthRegisterRequest(BaseModel):
    name: str
    email: str
    password: str


class AuthLoginRequest(BaseModel):
    email: str
    password: str


class RouteRequest(BaseModel):
    question: str


class FeedbackRequest(BaseModel):
    history_id: int | None = None
    is_correct: bool
    corrected_topic: str | None = None


class AssistantRequest(BaseModel):
    message: str


_TOPIC_GUIDES: dict[str, list[tuple[tuple[str, ...], str]]] = {
    "Python basics": [
        (
            ("list", "tuple"),
            "Lists are mutable (`[1, 2]`) — you can append, remove, or change items. Tuples are immutable (`(1, 2)`), slightly faster, and safe to use as dictionary keys.",
        ),
        (
            ("dict", "dictionary", "key"),
            "A Python `dict` stores `key: value` pairs using a hash table for O(1) average lookup. Use `.get(key, default)` to avoid `KeyError`.",
        ),
        (
            ("loop", "for", "while"),
            "Use `for` when iterating over a known sequence or `range()`, and `while` when repeating until a condition becomes false. Remember to update your loop variable to prevent infinite loops.",
        ),
        (
            ("function", "def", "return"),
            "Define reusable logic with `def name(params):`. Prefer `return` over `print()` when the caller needs to use the result.",
        ),
    ],
    "DSA": [
        (
            ("linked list", "reverse"),
            "To reverse a singly linked list iteratively in O(n) time and O(1) space: keep `prev = None`, `curr = head`, save `nxt = curr.next`, set `curr.next = prev`, then advance both pointers.",
        ),
        (
            ("binary search", "log n"),
            "Binary search works on **sorted** data. Compare the target with `mid`: if smaller, search the left half; if larger, search the right half. Halving the range each step gives O(log n) time.",
        ),
        (
            ("dynamic programming", "dp", "memo"),
            "Dynamic Programming applies when a problem has overlapping subproblems and optimal substructure. Start with recursion + memoization (top-down), then convert to an iterative table (bottom-up).",
        ),
        (
            ("stack", "queue", "heap", "priority"),
            "Stack = LIFO (undo, DFS). Queue = FIFO (BFS, scheduling). Heap / Priority Queue gives O(log n) insert and O(1) min/max peek (Dijkstra, top-k).",
        ),
    ],
    "Aptitude": [
        (
            ("speed", "distance", "time", "train"),
            "Use the core formula: **Speed = Distance / Time**. Convert units carefully (km/h to m/s: multiply by `5/18`; m/s to km/h: multiply by `18/5`).",
        ),
        (
            ("percent", "profit", "loss", "discount"),
            "Percentage change = `(New - Old) / Old × 100`. Profit % is always calculated on Cost Price (CP), while discount % is calculated on Marked Price (MP).",
        ),
        (
            ("ratio", "proportion", "average"),
            "Average = `Sum of observations / Count`. For weighted averages or mixtures, multiply each group value by its size before dividing by the total count.",
        ),
        (
            ("probability", "permutation", "combination"),
            "Probability = `Favorable outcomes / Total outcomes` (between 0 and 1). Use **Permutation** when order matters, and **Combination** when order does not.",
        ),
    ],
}


def _build_assistant_reply(message: str, topic: str, confidence: float, low_confidence: bool) -> str:
    lower = message.lower()
    hint = None
    for keywords, explanation in _TOPIC_GUIDES.get(topic, []):
        if any(k in lower for k in keywords):
            hint = explanation
            break
    if hint is None:
        if topic == "Python basics":
            hint = "Start by breaking the problem into inputs, variables, and expected output. Test a tiny example in Python first, then generalize with a loop or function."
        elif topic == "DSA":
            hint = "First write a brute-force solution and check its time/space complexity. Then look for a better data structure (hash map, stack, queue, heap) or pattern (two pointers, sliding window, binary search, DP)."
        else:
            hint = "Write down the given values, identify the exact quantity asked, check unit consistency, and plug into the core formula step by step."

    if low_confidence:
        prefix = f"I routed this to **{topic}** ({confidence}% confidence — low, so a mentor may review it)."
    else:
        prefix = f"I routed this to **{topic}** ({confidence}% confidence)."
    return f"{prefix}\n\n{hint}\n\nFollow-up: Try writing a quick attempt or share where you got stuck, and I'll guide the next step."


def _explain_prediction(text: str, predicted_topic: str, top_k: int = 5) -> list[str]:
    """Return top contributing words/n-grams from the input text for the predicted topic."""
    vectorizer = _model.named_steps["tfidf"]
    clf = _model.named_steps["classifier"]
    classes = list(clf.classes_)
    class_idx = classes.index(predicted_topic)
    vec = vectorizer.transform([text])
    feature_names = vectorizer.get_feature_names_out()
    coefs = clf.coef_[class_idx]
    nz = vec.nonzero()[1]
    scored = [(feature_names[i], float(vec[0, i] * coefs[i])) for i in nz]
    scored = [item for item in scored if item[1] > 0]
    scored.sort(key=lambda x: x[1], reverse=True)
    return [term for term, _ in scored[:top_k]]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/me")
def api_me(user: dict | None = Depends(get_current_user)) -> dict[str, object]:
    return {"authenticated": user is not None, "user": user}


@app.post("/api/auth/register")
def api_register(payload: AuthRegisterRequest, response: Response) -> dict[str, object]:
    name = payload.name.strip()
    email = payload.email.strip().lower()
    password = payload.password
    if len(name) < 2:
        raise HTTPException(status_code=400, detail="Please enter your full name.")
    if "@" not in email or "." not in email:
        raise HTTPException(status_code=400, detail="Please enter a valid email address.")
    if len(password) < 6:
        raise HTTPException(status_code=400, detail="Password must be at least 6 characters.")

    now = datetime.now(timezone.utc).isoformat()
    token = secrets.token_urlsafe(32)
    with get_conn() as conn:
        try:
            cur = conn.execute(
                "INSERT INTO users (name, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
                (name, email, hash_password(password), now),
            )
        except sqlite3.IntegrityError as exc:
            raise HTTPException(status_code=409, detail="Email is already registered.") from exc
        user_id = cur.lastrowid
        conn.execute(
            "INSERT INTO sessions (token, user_id, created_at) VALUES (?, ?, ?)",
            (token, user_id, now),
        )

    response.set_cookie(key=SESSION_COOKIE, value=token, httponly=True, samesite="lax", max_age=60 * 60 * 24 * 7)
    return {"user": {"id": user_id, "name": name, "email": email}}


@app.post("/api/auth/login")
def api_login(payload: AuthLoginRequest, response: Response) -> dict[str, object]:
    email = payload.email.strip().lower()
    with get_conn() as conn:
        row = conn.execute(
            "SELECT id, name, email, password_hash FROM users WHERE email = ?",
            (email,),
        ).fetchone()
        if not row or not verify_password(payload.password, row["password_hash"]):
            raise HTTPException(status_code=401, detail="Invalid email or password.")
        token = secrets.token_urlsafe(32)
        conn.execute(
            "INSERT INTO sessions (token, user_id, created_at) VALUES (?, ?, ?)",
            (token, row["id"], datetime.now(timezone.utc).isoformat()),
        )

    response.set_cookie(key=SESSION_COOKIE, value=token, httponly=True, samesite="lax", max_age=60 * 60 * 24 * 7)
    return {"user": {"id": row["id"], "name": row["name"], "email": row["email"]}}


@app.post("/api/auth/logout")
def api_logout(
    response: Response,
    session_token: str | None = Cookie(default=None, alias=SESSION_COOKIE),
) -> dict[str, str]:
    if session_token:
        with get_conn() as conn:
            conn.execute("DELETE FROM sessions WHERE token = ?", (session_token,))
    response.delete_cookie(key=SESSION_COOKIE)
    return {"status": "logged_out"}


@app.post("/route")
def route_question(
    payload: RouteRequest,
    user: dict | None = Depends(get_current_user),
) -> dict[str, object]:
    text = payload.question.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Question must not be empty.")
    prediction = str(_model.predict([text])[0])
    probs = _model.predict_proba([text])[0]
    classes = [str(c) for c in _model.classes_]
    probabilities = {
        cls: round(float(p) * 100, 1)
        for cls, p in sorted(zip(classes, probs), key=lambda x: x[1], reverse=True)
    }
    confidence = probabilities[prediction]
    low_confidence = confidence < 50.0
    routing_note = (
        "Low confidence — needs human mentor review."
        if low_confidence
        else "Routed with sufficient confidence."
    )
    top_keywords = _explain_prediction(text, prediction)

    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO history (user_id, question, topic, confidence, created_at) VALUES (?, ?, ?, ?, ?)",
            (user["id"] if user else None, text, prediction, confidence, datetime.now(timezone.utc).isoformat()),
        )
        history_id = cur.lastrowid

    return {
        "history_id": history_id,
        "question": text,
        "topic": prediction,
        "confidence": confidence,
        "low_confidence": low_confidence,
        "routing_note": routing_note,
        "top_keywords": top_keywords,
        "probabilities": probabilities,
    }


@app.post("/api/feedback")
def api_feedback(
    payload: FeedbackRequest,
    user: dict | None = Depends(get_current_user),
) -> dict[str, str]:
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO feedback (history_id, user_id, is_correct, corrected_topic, created_at) VALUES (?, ?, ?, ?, ?)",
            (
                payload.history_id,
                user["id"] if user else None,
                1 if payload.is_correct else 0,
                payload.corrected_topic,
                datetime.now(timezone.utc).isoformat(),
            ),
        )
    return {"status": "saved"}


@app.post("/api/assistant")
def api_assistant(payload: AssistantRequest) -> dict[str, object]:
    text = payload.message.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Message must not be empty.")
    prediction = str(_model.predict([text])[0])
    probs = _model.predict_proba([text])[0]
    classes = [str(c) for c in _model.classes_]
    prob_map = {cls: round(float(p) * 100, 1) for cls, p in zip(classes, probs)}
    confidence = prob_map[prediction]
    low_confidence = confidence < 50.0
    reply = _build_assistant_reply(text, prediction, confidence, low_confidence)
    return {
        "topic": prediction,
        "confidence": confidence,
        "low_confidence": low_confidence,
        "top_keywords": _explain_prediction(text, prediction),
        "reply": reply,
    }


@app.get("/api/history")
def api_history(user: dict | None = Depends(get_current_user)) -> dict[str, object]:
    if not user:
        raise HTTPException(status_code=401, detail="Please log in to view your history.")
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT id, question, topic, confidence, created_at FROM history WHERE user_id = ? ORDER BY id DESC LIMIT 30",
            (user["id"],),
        ).fetchall()
    return {"items": [dict(r) for r in rows]}


@app.get("/api/evaluation")
def api_evaluation() -> dict[str, object]:
    return _EVAL


@app.get("/api/dataset")
def api_dataset(topic: str = "", q: str = "") -> dict[str, object]:
    df = _df.copy()
    if topic and topic != "All":
        df = df[df["topic"] == topic]
    if q.strip():
        df = df[df["question"].str.contains(q.strip(), case=False, na=False)]
    rows = df.to_dict(orient="records")
    return {"count": len(rows), "items": rows}


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Consistency.AI — Doubt Router Platform</title>
  <style>
    :root {
      --blue: #2563EB;
      --blue-dark: #1d4ed8;
      --sky: #4FB3F0;
      --ink: #0B1220;
      --muted: #475569;
      --bg: #F2F5FD;
      --card: #FFFFFF;
      --border: #E2E8F0;
      --ok: #10B981;
      --warn: #F59E0B;
      --err: #EF4444;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--ink);
      min-height: 100vh;
    }
    header.nav {
      position: sticky;
      top: 0;
      z-index: 20;
      background: rgba(255, 255, 255, 0.92);
      backdrop-filter: blur(8px);
      border-bottom: 1px solid var(--border);
    }
    .nav-inner {
      max-width: 1120px;
      margin: 0 auto;
      padding: 14px 20px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 10px;
      font-weight: 800;
      font-size: 18px;
      color: var(--ink);
      cursor: pointer;
    }
    .brand-dot {
      width: 30px;
      height: 30px;
      border-radius: 9px;
      background: linear-gradient(135deg, var(--blue), var(--sky));
      display: grid;
      place-items: center;
      color: #fff;
      font-size: 15px;
      font-weight: 800;
    }
    .nav-links {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }
    .btn {
      border: 1px solid transparent;
      border-radius: 10px;
      padding: 8px 14px;
      font-size: 14px;
      font-weight: 600;
      cursor: pointer;
      transition: all 0.15s ease;
    }
    .btn-ghost { background: transparent; color: var(--ink); }
    .btn-ghost:hover { background: var(--bg); }
    .btn-outline { background: #fff; border-color: var(--border); color: var(--ink); }
    .btn-outline:hover { border-color: var(--blue); color: var(--blue); }
    .btn-primary { background: var(--blue); color: #fff; }
    .btn-primary:hover { background: var(--blue-dark); }
    .btn-danger { background: #fee2e2; color: #b91c1c; }
    .btn-danger:hover { background: #fecaca; }

    .container { max-width: 1120px; margin: 0 auto; padding: 28px 20px 60px; }
    .view { display: none; }
    .view.active { display: block; }

    .hero {
      background: linear-gradient(135deg, #0B1220 0%, #1e3a8a 65%, #2563EB 100%);
      color: #fff;
      border-radius: 20px;
      padding: 48px 36px;
      display: grid;
      grid-template-columns: 1.3fr 1fr;
      gap: 32px;
      align-items: center;
      box-shadow: 0 20px 48px rgba(11, 18, 32, 0.18);
    }
    @media (max-width: 820px) {
      .hero { grid-template-columns: 1fr; padding: 32px 24px; }
    }
    .pill {
      display: inline-block;
      padding: 5px 12px;
      border-radius: 999px;
      background: rgba(79, 179, 240, 0.2);
      color: #dbeafe;
      font-size: 12px;
      font-weight: 600;
      margin-bottom: 14px;
    }
    .hero h1 { font-size: clamp(28px, 4vw, 42px); line-height: 1.12; margin-bottom: 14px; }
    .hero p { color: #dbeafe; font-size: 16px; line-height: 1.6; margin-bottom: 24px; }
    .hero-actions { display: flex; gap: 12px; flex-wrap: wrap; }
    .hero-stats {
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      gap: 14px;
    }
    .stat-glass {
      background: rgba(255, 255, 255, 0.1);
      border: 1px solid rgba(255, 255, 255, 0.18);
      border-radius: 14px;
      padding: 18px;
    }
    .stat-glass .num { font-size: 28px; font-weight: 800; color: #fff; }
    .stat-glass .lbl { font-size: 13px; color: #cbd5e1; margin-top: 4px; }

    .features {
      margin-top: 28px;
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 16px;
    }
    @media (max-width: 820px) { .features { grid-template-columns: 1fr; } }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 24px;
      box-shadow: 0 8px 24px rgba(11, 18, 32, 0.04);
    }
    .card h3 { font-size: 17px; margin-bottom: 8px; }
    .card p { font-size: 14px; color: var(--muted); line-height: 1.55; }

    .auth-wrap { max-width: 440px; margin: 32px auto; }
    #view-login.active { display: block; }
    .auth-screen {
      min-height: calc(100vh - 145px);
      display: grid;
      grid-template-columns: minmax(340px, 1fr) minmax(360px, 1fr);
      align-items: center;
      gap: clamp(32px, 7vw, 110px);
      padding: 24px clamp(8px, 4vw, 64px) 48px;
    }
    .auth-panel { width: min(100%, 480px); margin: 0 auto; }
    .auth-heading { font-size: clamp(32px, 3vw, 42px); letter-spacing: -1.5px; margin-bottom: 6px; }
    .auth-subtitle { color: var(--muted); margin-bottom: 30px; }
    .auth-screen .auth-tabs { max-width: 100%; }
    .auth-screen .field input { height: 52px; border: 1px solid #dce2eb; border-radius: 12px; padding: 0 16px; }
    .auth-screen .field label { font-size: 14px; font-weight: 500; margin-bottom: 8px; }
    .auth-screen #auth-submit { height: 54px; border-radius: 12px; margin-top: 8px; font-size: 16px; box-shadow: 0 5px 12px rgba(47, 79, 238, .2); }
    .auth-screen .auth-tabs { display: none; }
    .auth-side {
      min-height: 510px; position: relative; overflow: hidden; display: grid; place-items: center;
      border-radius: 28px; background: radial-gradient(ellipse at 50% 48%, #e5eaff 0 37%, transparent 38%), #f8f9fc;
    }
    .study-orbit { position: absolute; width: 76%; aspect-ratio: 1; border: 1px solid #d7def7; border-radius: 50%; }
    .study-card { position: absolute; z-index: 1; width: 210px; padding: 22px; background: white; border: 1px solid #e7eaf1; border-radius: 20px; box-shadow: 0 20px 55px #3547751a; text-align: center; }
    .study-card h3 { margin: 9px 0 5px; font-size: 18px; }
    .study-card p { color: var(--muted); font-size: 13px; line-height: 1.5; }
    .study-icon { width: 72px; height: 72px; display: grid; place-items: center; margin: auto; border-radius: 22px; color: white; font-size: 30px; font-weight: 800; background: linear-gradient(145deg, #3158f5, #8199ff); transform: rotate(-6deg); }
    .study-chip { position: absolute; z-index: 2; padding: 13px 17px; background: white; border: 1px solid #e7eaf1; border-radius: 15px; box-shadow: 0 12px 32px #35477518; color: #35415e; font-size: 13px; font-weight: 700; }
    .study-chip.one { top: 18%; left: 8%; transform: rotate(-7deg); }
    .study-chip.two { right: 7%; bottom: 19%; transform: rotate(6deg); }
    .study-chip.three { left: 8%; bottom: 15%; color: #3158f5; }
    @media (max-width: 820px) {
      .auth-screen { grid-template-columns: 1fr; padding: 12px 4px 40px; }
      .auth-side { display: none; }
      .auth-panel { max-width: 480px; }
    }
    .auth-tabs {
      display: grid;
      grid-template-columns: 1fr 1fr;
      background: var(--bg);
      padding: 4px;
      border-radius: 12px;
      margin-bottom: 20px;
    }
    .auth-tab {
      border: none;
      background: transparent;
      padding: 10px;
      font-weight: 600;
      border-radius: 9px;
      cursor: pointer;
      color: var(--muted);
    }
    .auth-tab.active { background: #fff; color: var(--ink); box-shadow: 0 2px 6px rgba(0,0,0,0.06); }
    .field { margin-bottom: 14px; }
    .field label { display: block; font-size: 13px; font-weight: 600; margin-bottom: 6px; }
    .field input, textarea, select {
      width: 100%;
      padding: 10px 12px;
      border: 1.5px solid #cbd5e1;
      border-radius: 10px;
      font-size: 14px;
      font-family: inherit;
      background: #fff;
    }
    .field input:focus, textarea:focus, select:focus { outline: none; border-color: var(--blue); }
    .alert {
      padding: 10px 12px;
      border-radius: 10px;
      font-size: 13px;
      margin-bottom: 14px;
      display: none;
    }
    .alert.err { background: #fee2e2; color: #991b1b; display: block; }
    .alert.ok { background: #dcfce7; color: #166534; display: block; }

    .dash-top {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 12px;
      margin-bottom: 20px;
    }
    .subtabs {
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
      margin-bottom: 20px;
    }
    .subtab {
      border: 1px solid var(--border);
      background: #fff;
      padding: 9px 16px;
      border-radius: 10px;
      font-weight: 600;
      font-size: 14px;
      cursor: pointer;
    }
    .subtab.active { background: var(--blue); color: #fff; border-color: var(--blue); }

    .router-grid {
      display: grid;
      grid-template-columns: 1.2fr 0.8fr;
      gap: 20px;
    }
    @media (max-width: 860px) { .router-grid { grid-template-columns: 1fr; } }

    .chips { display: flex; flex-wrap: wrap; gap: 8px; margin: 12px 0 16px; }
    .chip {
      background: var(--bg);
      border: 1px solid #cbd5e1;
      border-radius: 999px;
      padding: 6px 12px;
      font-size: 12px;
      cursor: pointer;
    }
    .chip:hover { border-color: var(--blue); color: var(--blue); }

    .result-box {
      margin-top: 18px;
      padding: 18px;
      border-radius: 12px;
      background: var(--bg);
      border: 1px solid #dbeafe;
      display: none;
    }
    .badge {
      display: inline-block;
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 700;
    }
    .badge-python { background: #dbeafe; color: #1d4ed8; }
    .badge-dsa { background: #dcfce7; color: #166534; }
    .badge-aptitude { background: #fef3c7; color: #92400e; }

    .bar-row {
      display: grid;
      grid-template-columns: 120px 1fr 48px;
      align-items: center;
      gap: 10px;
      font-size: 13px;
      margin-top: 10px;
    }
    .track { height: 9px; background: #dbeafe; border-radius: 999px; overflow: hidden; }
    .fill { height: 100%; background: linear-gradient(90deg, var(--blue), var(--sky)); border-radius: 999px; }

    table { width: 100%; border-collapse: collapse; font-size: 13px; }
    th, td { padding: 10px 12px; border-bottom: 1px solid var(--border); text-align: left; }
    th { background: var(--bg); font-weight: 700; color: var(--ink); }
    .cm-cell { text-align: center; font-weight: 700; }
    .cm-diag { background: #dbeafe; color: #1d4ed8; }
    .history-item {
      padding: 12px;
      border: 1px solid var(--border);
      border-radius: 10px;
      margin-bottom: 10px;
      background: #fff;
    }
    .history-meta {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-top: 6px;
      font-size: 12px;
      color: var(--muted);
    }
  </style>
</head>
<body>
  <header class="nav">
    <div class="nav-inner">
      <div class="brand" onclick="showView('home')">
        <span class="brand-dot">C</span>
        <span>Consistency.AI Doubt Router</span>
      </div>
      <div class="nav-links" id="nav-links"></div>
    </div>
  </header>

  <main class="container">
    <!-- HOME VIEW -->
    <section id="view-home" class="view active">
      <div class="hero">
        <div>
          <span class="pill">A4 · AI/ML Developer Assignment · Live on Render</span>
          <h1>Intelligent Student Doubt Routing</h1>
          <p>
            Automatically classify student questions into <strong>Python basics</strong>, <strong>DSA</strong>,
            or <strong>Aptitude</strong> using a reproducible TF-IDF + Logistic Regression pipeline with
            transparent evaluation, confidence scores, and per-user history.
          </p>
          <div class="hero-actions">
            <button class="btn btn-primary" onclick="goDashboardOrLogin()">Open Dashboard</button>
            <button class="btn btn-outline" onclick="showView('login')">Sign In / Demo</button>
          </div>
        </div>
        <div class="hero-stats">
          <div class="stat-glass">
            <div class="num">72</div>
            <div class="lbl">Labelled Questions (24/class)</div>
          </div>
          <div class="stat-glass">
            <div class="num" id="home-acc">61.1%</div>
            <div class="lbl">Held-out Test Accuracy</div>
          </div>
          <div class="stat-glass">
            <div class="num">3</div>
            <div class="lbl">Course Topic Queues</div>
          </div>
          <div class="stat-glass">
            <div class="num">REST</div>
            <div class="lbl">Live /route JSON API</div>
          </div>
        </div>
      </div>

      <div class="features">
        <div class="card">
          <h3>Real-Time Doubt Classifier</h3>
          <p>Powered by n-gram TF-IDF vectorization (1–2 grams) and balanced Logistic Regression with probability breakdowns for every prediction.</p>
        </div>
        <div class="card">
          <h3>Honest Model Evaluation</h3>
          <p>Inspect the reproducible 75/25 stratified train/test split, confusion matrix, and real misclassified examples directly in the dashboard.</p>
        </div>
        <div class="card">
          <h3>Accounts &amp; Persistent History</h3>
          <p>Includes full Register, Login, and Logout flows backed by SQLite with salted PBKDF2 password hashing and HttpOnly session cookies.</p>
        </div>
      </div>
    </section>

    <!-- LOGIN / REGISTER VIEW -->
    <section id="view-login" class="view">
      <div class="auth-screen">
      <div class="auth-panel">
        <h1 class="auth-heading" id="auth-heading">Welcome back</h1>
        <p class="auth-subtitle" id="auth-subtitle">Log in to continue your progress</p>
        <div class="auth-tabs">
          <button class="auth-tab active" id="tab-login" onclick="setAuthMode('login')">Sign In</button>
          <button class="auth-tab" id="tab-register" onclick="setAuthMode('register')">Create Account</button>
        </div>
        <div id="auth-alert" class="alert"></div>

        <form id="auth-form" onsubmit="submitAuth(event)">
          <div class="field" id="name-field" style="display:none;">
            <label for="auth-name">Full Name</label>
            <input id="auth-name" type="text" placeholder="Veeramreddy Ramya" />
          </div>
          <div class="field">
            <label for="auth-email">Email</label>
            <input id="auth-email" type="email" required placeholder="you@example.com" />
          </div>
          <div class="field">
            <label for="auth-password">Password</label>
            <input id="auth-password" type="password" required placeholder="At least 6 characters" />
          </div>
          <button class="btn btn-primary" style="width:100%;" type="submit" id="auth-submit">Sign In</button>
        </form>

        <p style="text-align:center; margin-top:22px; color:var(--muted); font-size:14px;" id="auth-switch">New to Consistency.AI? <button class="btn btn-ghost" type="button" onclick="setAuthMode('register')" style="padding:0;color:var(--blue);">Create account</button></p>
        <button class="btn btn-ghost" type="button" onclick="fillDemo()" style="display:block;margin:14px auto 0;color:var(--muted);font-size:12px;">Fill demo account</button>
      </div>
      <div class="auth-side" aria-hidden="true">
        <div class="study-orbit"></div><div class="study-card"><div class="study-icon">?</div><h3>Keep learning</h3><p>Your questions find the right learning path.</p></div>
        <span class="study-chip one">📘 Python basics</span><span class="study-chip two">⌘ DSA</span><span class="study-chip three">✓ Aptitude</span>
      </div>
      </div>
    </section>

    <!-- DASHBOARD VIEW -->
    <section id="view-dashboard" class="view">
      <div class="dash-top">
        <div>
          <h2 id="dash-greeting">Dashboard</h2>
          <p style="color:var(--muted); font-size:14px;">Classify doubts, inspect model evaluation, and explore the training dataset.</p>
        </div>
        <button class="btn btn-danger" onclick="logout()">Log Out</button>
      </div>

      <div class="subtabs">
        <button class="subtab active" id="subtab-router" onclick="setDashTab('router')">Doubt Router</button>
        <button class="subtab" id="subtab-assistant" onclick="setDashTab('assistant')">AI Assistant</button>
        <button class="subtab" id="subtab-eval" onclick="setDashTab('eval')">Model Evaluation</button>
        <button class="subtab" id="subtab-dataset" onclick="setDashTab('dataset')">Dataset Explorer (72)</button>
      </div>

      <!-- ROUTER PANEL -->
      <div id="panel-router" class="router-grid">
        <div class="card">
          <h3>Ask / Route a Student Doubt</h3>
          <p style="margin-bottom:12px;">Type any student question to get its topic and model probability breakdown.</p>
          <textarea id="question-input" rows="4" placeholder="e.g., How do I reverse a linked list in Python?"></textarea>
          <div class="chips">
            <button class="chip" type="button" onclick="setQuestion('What is the difference between a list and a tuple in Python?')">Python example</button>
            <button class="chip" type="button" onclick="setQuestion('How does binary search achieve O(log n) time complexity?')">DSA example</button>
            <button class="chip" type="button" onclick="setQuestion('A train travels 120 km in 2 hours. What is its average speed?')">Aptitude example</button>
          </div>
          <button class="btn btn-primary" style="width:100%;" onclick="runRoute()">Route Question</button>
          <div id="route-result" class="result-box"></div>
        </div>

        <div class="card">
          <h3>Your Recent History</h3>
          <p style="margin-bottom:12px;">Saved per account in SQLite.</p>
          <div id="history-list" style="font-size:13px; color:var(--muted);">No routed questions yet.</div>
        </div>
      </div>

      <!-- AI ASSISTANT PANEL -->
      <div id="panel-assistant" class="card" style="display:none;">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:12px;">
          <div>
            <h3>Consistency.AI Study Assistant</h3>
            <p>Ask any Python, DSA, or Aptitude doubt. The ML router classifies your topic first, then the assistant gives tailored guidance.</p>
          </div>
          <button class="btn btn-outline" type="button" onclick="clearChat()">Clear Chat</button>
        </div>
        <div id="chat-log" style="max-height:360px; overflow-y:auto; padding:14px; background:var(--bg); border:1px solid var(--border); border-radius:12px; margin-bottom:12px;">
          <div style="font-size:13px; color:var(--muted);">Hi! I'm your Consistency.AI Study Assistant. Ask me a question about Python basics, DSA, or Aptitude to get started.</div>
        </div>
        <div class="chips" style="margin-bottom:10px;">
          <button class="chip" type="button" onclick="askAssistantQuick('What is the difference between a list and a tuple?')">List vs tuple</button>
          <button class="chip" type="button" onclick="askAssistantQuick('How do I reverse a linked list?')">Reverse linked list</button>
          <button class="chip" type="button" onclick="askAssistantQuick('A train travels 120 km in 2 hours. What is its speed?')">Train speed problem</button>
        </div>
        <form onsubmit="sendAssistant(event)" style="display:flex; gap:10px;">
          <input id="chat-input" type="text" placeholder="Type your doubt here..." style="flex:1; padding:10px 12px; border:1.5px solid #cbd5e1; border-radius:10px; font-size:14px;" />
          <button class="btn btn-primary" type="submit">Send</button>
        </form>
      </div>

      <!-- EVALUATION PANEL -->
      <div id="panel-eval" style="display:none;">
        <div class="router-grid">
          <div class="card">
            <h3>Held-Out Confusion Matrix (75/25 Split)</h3>
            <p style="margin-bottom:14px;">Rows = Actual topic, Columns = Predicted topic. Evaluated with <code>random_state=42</code>.</p>
            <div id="eval-cm"></div>
          </div>
          <div class="card">
            <h3>Summary Metrics</h3>
            <div id="eval-summary" style="margin-top:12px;"></div>
          </div>
        </div>
        <div class="card" style="margin-top:20px;">
          <h3>Model Comparison (Held-Out Test + 5-Fold Cross-Validation)</h3>
          <p style="margin-bottom:12px;">Comparing baseline Multinomial Naive Bayes against our n-gram Logistic Regression classifier.</p>
          <div style="overflow-x:auto;" id="eval-compare"></div>
        </div>
        <div class="card" style="margin-top:20px;">
          <h3>3 Misclassified Examples (Honest Error Analysis)</h3>
          <p style="margin-bottom:12px;">Examples from the held-out test split where the TF-IDF classifier predicted the wrong topic.</p>
          <div id="eval-mistakes"></div>
        </div>
      </div>

      <!-- DATASET PANEL -->
      <div id="panel-dataset" class="card" style="display:none;">
        <div style="display:flex; gap:10px; flex-wrap:wrap; margin-bottom:14px;">
          <select id="ds-topic" style="max-width:200px;" onchange="loadDataset()">
            <option value="All">All Topics</option>
            <option value="Python basics">Python basics</option>
            <option value="DSA">DSA</option>
            <option value="Aptitude">Aptitude</option>
          </select>
          <input id="ds-search" type="text" placeholder="Search questions..." style="max-width:300px;" oninput="loadDataset()" />
          <span id="ds-count" style="align-self:center; font-size:13px; color:var(--muted);"></span>
        </div>
        <div style="overflow-x:auto;">
          <table>
            <thead><tr><th style="width:60px;">#</th><th>Question</th><th style="width:150px;">Topic</th></tr></thead>
            <tbody id="ds-body"></tbody>
          </table>
        </div>
      </div>
    </section>
  </main>

  <script>
    let currentUser = null;
    let authMode = 'login';

    function badgeClass(topic) {
      if (topic === 'Python basics') return 'badge badge-python';
      if (topic === 'DSA') return 'badge badge-dsa';
      return 'badge badge-aptitude';
    }

    function renderNav() {
      const el = document.getElementById('nav-links');
      if (currentUser) {
        el.innerHTML = `
          <button class="btn btn-ghost" onclick="showView('home')">Home</button>
          <button class="btn btn-primary" onclick="showView('dashboard')">Dashboard</button>
          <button class="btn btn-outline" onclick="logout()">Logout (${currentUser.name})</button>
        `;
      } else {
        el.innerHTML = `
          <button class="btn btn-ghost" onclick="showView('home')">Home</button>
          <button class="btn btn-outline" onclick="setAuthMode('login'); showView('login')">Login</button>
          <button class="btn btn-primary" onclick="setAuthMode('register'); showView('login')">Sign Up</button>
        `;
      }
    }

    function showView(name) {
      if (name === 'dashboard' && !currentUser) {
        showView('login');
        return;
      }
      document.querySelectorAll('.view').forEach(v => v.classList.remove('active'));
      document.getElementById('view-' + name).classList.add('active');
      if (name === 'dashboard') {
        document.getElementById('dash-greeting').textContent = `Welcome, ${currentUser.name}`;
        loadHistory();
        loadEval();
        loadDataset();
      }
    }

    function goDashboardOrLogin() {
      showView(currentUser ? 'dashboard' : 'login');
    }

    function setAuthMode(mode) {
      authMode = mode;
      document.getElementById('tab-login').classList.toggle('active', mode === 'login');
      document.getElementById('tab-register').classList.toggle('active', mode === 'register');
      document.getElementById('name-field').style.display = mode === 'register' ? 'block' : 'none';
      document.getElementById('auth-submit').textContent = mode === 'register' ? 'Create Account' : 'Sign In';
      document.getElementById('auth-heading').textContent = mode === 'register' ? 'Create account' : 'Welcome back';
      document.getElementById('auth-subtitle').textContent = mode === 'register' ? 'Start routing your learning questions' : 'Log in to continue your progress';
      document.getElementById('auth-switch').innerHTML = mode === 'register' ? 'Already have an account? <button class="btn btn-ghost" type="button" onclick="setAuthMode(\'login\')" style="padding:0;color:var(--blue);">Log in</button>' : 'New to Consistency.AI? <button class="btn btn-ghost" type="button" onclick="setAuthMode(\'register\')" style="padding:0;color:var(--blue);">Create account</button>';
      const alertEl = document.getElementById('auth-alert');
      alertEl.className = 'alert';
      alertEl.textContent = '';
    }

    function fillDemo() {
      setAuthMode('login');
      document.getElementById('auth-email').value = 'demo@consistency.ai';
      document.getElementById('auth-password').value = 'demo1234';
    }

    async function submitAuth(e) {
      e.preventDefault();
      const alertEl = document.getElementById('auth-alert');
      const email = document.getElementById('auth-email').value.trim();
      const password = document.getElementById('auth-password').value;
      const body = authMode === 'register'
        ? { name: document.getElementById('auth-name').value.trim(), email, password }
        : { email, password };

      const res = await fetch(authMode === 'register' ? '/api/auth/register' : '/api/auth/login', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body)
      });
      const data = await res.json();
      if (!res.ok) {
        alertEl.textContent = data.detail || 'Authentication failed';
        alertEl.className = 'alert err';
        return;
      }
      currentUser = data.user;
      renderNav();
      showView('dashboard');
    }

    async function logout() {
      await fetch('/api/auth/logout', { method: 'POST' });
      currentUser = null;
      renderNav();
      showView('home');
    }

    function setDashTab(tab) {
      ['router', 'assistant', 'eval', 'dataset'].forEach(t => {
        document.getElementById('subtab-' + t).classList.toggle('active', t === tab);
        document.getElementById('panel-' + t).style.display = t === tab ? (t === 'router' ? 'grid' : 'block') : 'none';
      });
    }

    function clearChat() {
      document.getElementById('chat-log').innerHTML =
        '<div style="font-size:13px; color:var(--muted);">Chat cleared. Ask another Python, DSA, or Aptitude doubt!</div>';
    }

    function askAssistantQuick(text) {
      document.getElementById('chat-input').value = text;
      sendAssistant(new Event('submit'));
    }

    async function sendAssistant(e) {
      e.preventDefault();
      const input = document.getElementById('chat-input');
      const msg = input.value.trim();
      if (!msg) return;
      input.value = '';
      const log = document.getElementById('chat-log');
      log.innerHTML += `
        <div style="margin:8px 0; display:flex; justify-content:flex-end;">
          <div style="background:var(--blue); color:#fff; padding:10px 14px; border-radius:12px 12px 2px 12px; max-width:80%; font-size:14px;">${msg}</div>
        </div>
      `;
      const res = await fetch('/api/assistant', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: msg })
      });
      const data = await res.json();
      const formatted = (data.reply || data.detail || 'Error').replace(/\n/g, '<br/>').replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
      const badge = data.topic ? `<div style="margin-bottom:6px;"><span class="${badgeClass(data.topic)}">${data.topic} · ${data.confidence}%</span></div>` : '';
      log.innerHTML += `
        <div style="margin:8px 0; display:flex; justify-content:flex-start;">
          <div style="background:#fff; border:1px solid var(--border); padding:10px 14px; border-radius:12px 12px 12px 2px; max-width:85%; font-size:14px; line-height:1.5;">
            ${badge}${formatted}
          </div>
        </div>
      `;
      log.scrollTop = log.scrollHeight;
    }

    function setQuestion(text) {
      document.getElementById('question-input').value = text;
    }

    async function runRoute() {
      const q = document.getElementById('question-input').value.trim();
      if (!q) return;
      const res = await fetch('/route', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: q })
      });
      const data = await res.json();
      const box = document.getElementById('route-result');
      if (!res.ok) {
        box.innerHTML = `<span style="color:#b91c1c;">${data.detail || 'Error'}</span>`;
        box.style.display = 'block';
        return;
      }
      const bars = Object.entries(data.probabilities).map(([cls, pct]) => `
        <div class="bar-row">
          <span>${cls}</span>
          <div class="track"><div class="fill" style="width:${pct}%"></div></div>
          <span>${pct}%</span>
        </div>
      `).join('');
      const warnHtml = data.low_confidence
        ? `<div style="margin-top:10px; padding:8px 10px; border-radius:8px; background:#fef3c7; color:#92400e; font-size:12px; font-weight:600;">&#9888; ${data.routing_note}</div>`
        : '';
      const kwHtml = (data.top_keywords && data.top_keywords.length)
        ? `<div style="margin-top:12px; font-size:12px; color:var(--muted);">Top keywords: ${data.top_keywords.map(k => `<span class="chip" style="cursor:default; margin-left:4px;">${k}</span>`).join('')}</div>`
        : '';
      const fbHtml = `
        <div id="fb-box" style="margin-top:14px; padding-top:12px; border-top:1px solid var(--border); font-size:12px;">
          <span>Was this prediction right?</span>
          <button class="chip" type="button" onclick="sendFeedback(${data.history_id}, true, null)">&#128077; Yes</button>
          <button class="chip" type="button" onclick="sendFeedback(${data.history_id}, false, 'Python basics')">&#128078; Python</button>
          <button class="chip" type="button" onclick="sendFeedback(${data.history_id}, false, 'DSA')">&#128078; DSA</button>
          <button class="chip" type="button" onclick="sendFeedback(${data.history_id}, false, 'Aptitude')">&#128078; Aptitude</button>
        </div>
      `;
      box.innerHTML = `
        <div style="display:flex; justify-content:space-between; align-items:center;">
          <span class="${badgeClass(data.topic)}">${data.topic}</span>
          <span style="font-size:13px; color:var(--muted);">Confidence: <strong>${data.confidence}%</strong></span>
        </div>
        ${warnHtml}
        ${bars}
        ${kwHtml}
        ${fbHtml}
      `;
      box.style.display = 'block';
      loadHistory();
    }

    async function sendFeedback(historyId, isCorrect, correctedTopic) {
      await fetch('/api/feedback', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ history_id: historyId, is_correct: isCorrect, corrected_topic: correctedTopic })
      });
      const fb = document.getElementById('fb-box');
      if (fb) {
        fb.innerHTML = isCorrect
          ? '<span style="color:#166534; font-weight:600;">&#10003; Thanks for confirming! Feedback saved.</span>'
          : `<span style="color:#1d4ed8; font-weight:600;">&#10003; Thanks! Suggested correction (${correctedTopic}) saved for retraining.</span>`;
      }
    }

    async function loadHistory() {
      if (!currentUser) return;
      const res = await fetch('/api/history');
      if (!res.ok) return;
      const data = await res.json();
      const el = document.getElementById('history-list');
      if (!data.items.length) {
        el.innerHTML = 'No routed questions yet. Try one on the left!';
        return;
      }
      el.innerHTML = data.items.map(item => `
        <div class="history-item">
          <div style="color:var(--ink); font-size:13px;">${item.question}</div>
          <div class="history-meta">
            <span class="${badgeClass(item.topic)}">${item.topic}</span>
            <span>${item.confidence}%</span>
          </div>
        </div>
      `).join('');
    }

    async function loadEval() {
      const res = await fetch('/api/evaluation');
      const ev = await res.json();
      document.getElementById('home-acc').textContent = ev.accuracy_pct + '%';
      const head = `<tr><th>Actual \\ Pred</th>${ev.labels.map(l => `<th style="text-align:center;">${l}</th>`).join('')}</tr>`;
      const body = ev.confusion_matrix.map((row, i) => `
        <tr>
          <td><strong>${ev.labels[i]}</strong></td>
          ${row.map((val, j) => `<td class="cm-cell ${i === j ? 'cm-diag' : ''}">${val}</td>`).join('')}
        </tr>
      `).join('');
      document.getElementById('eval-cm').innerHTML = `<table><thead>${head}</thead><tbody>${body}</tbody></table>`;
      document.getElementById('eval-summary').innerHTML = `
        <p style="font-size:14px; margin-bottom:8px;"><strong>Held-out Accuracy:</strong> ${ev.accuracy_pct}% (${ev.correct}/${ev.total_test})</p>
        <p style="font-size:14px; margin-bottom:8px;"><strong>Total Dataset:</strong> ${ev.total_dataset} questions</p>
        <p style="font-size:14px;"><strong>Class Distribution:</strong> ${Object.entries(ev.per_class).map(([k, v]) => `${k}: ${v}`).join(' · ')}</p>
      `;
      document.getElementById('eval-compare').innerHTML = `
        <table>
          <thead><tr><th>Model</th><th>Test Acc</th><th>Macro P</th><th>Macro R</th><th>Macro F1</th><th>5-Fold CV (mean &plusmn; std)</th></tr></thead>
          <tbody>
            ${(ev.comparison || []).map(c => `
              <tr>
                <td><strong>${c.model}</strong></td>
                <td>${c.accuracy_pct}%</td>
                <td>${c.precision_pct}%</td>
                <td>${c.recall_pct}%</td>
                <td>${c.f1_pct}%</td>
                <td>${c.cv_mean_pct}% &plusmn; ${c.cv_std_pct}%</td>
              </tr>
            `).join('')}
          </tbody>
        </table>
      `;
      document.getElementById('eval-mistakes').innerHTML = `
        <table>
          <thead><tr><th>Question</th><th>Actual</th><th>Predicted</th></tr></thead>
          <tbody>
            ${ev.mistakes.map(m => `
              <tr>
                <td>${m.question}</td>
                <td><span class="${badgeClass(m.actual)}">${m.actual}</span></td>
                <td><span class="${badgeClass(m.predicted)}">${m.predicted}</span></td>
              </tr>
            `).join('')}
          </tbody>
        </table>
      `;
    }

    async function loadDataset() {
      const topic = document.getElementById('ds-topic').value;
      const q = document.getElementById('ds-search').value;
      const res = await fetch(`/api/dataset?topic=${encodeURIComponent(topic)}&q=${encodeURIComponent(q)}`);
      const data = await res.json();
      document.getElementById('ds-count').textContent = `${data.count} question(s)`;
      document.getElementById('ds-body').innerHTML = data.items.map((r, i) => `
        <tr><td>${i + 1}</td><td>${r.question}</td><td><span class="${badgeClass(r.topic)}">${r.topic}</span></td></tr>
      `).join('');
    }

    async function init() {
      const res = await fetch('/api/me');
      const data = await res.json();
      currentUser = data.user;
      renderNav();
      loadEval();
    }
    init();
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return HTML_PAGE
