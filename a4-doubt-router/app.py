"""Render-ready FastAPI web demo for the Consistency.AI Doubt Router (A4)."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from router import train_model

app = FastAPI(title="Consistency.AI Doubt Router", version="1.0.0")
_model = train_model()


class RouteRequest(BaseModel):
    question: str


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/route")
def route_question(payload: RouteRequest) -> dict[str, object]:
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
    return {
        "question": text,
        "topic": prediction,
        "probabilities": probabilities,
    }


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Consistency.AI — Doubt Router</title>
  <style>
    :root {
      --blue: #2563EB;
      --sky: #4FB3F0;
      --ink: #0B1220;
      --bg: #F2F5FD;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--ink);
      min-height: 100vh;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 24px;
    }
    .card {
      background: #fff;
      width: 100%;
      max-width: 640px;
      border-radius: 16px;
      padding: 32px;
      box-shadow: 0 12px 32px rgba(11, 18, 32, 0.08);
    }
    .badge {
      display: inline-block;
      background: rgba(37, 99, 235, 0.1);
      color: var(--blue);
      font-weight: 600;
      font-size: 12px;
      padding: 4px 10px;
      border-radius: 999px;
      margin-bottom: 12px;
    }
    h1 { font-size: 26px; margin-bottom: 8px; }
    p.sub { color: #475569; font-size: 15px; margin-bottom: 20px; line-height: 1.5; }
    textarea {
      width: 100%;
      min-height: 96px;
      padding: 12px 14px;
      border: 1.5px solid #cbd5e1;
      border-radius: 10px;
      font-size: 15px;
      font-family: inherit;
      resize: vertical;
      margin-bottom: 12px;
    }
    textarea:focus { outline: none; border-color: var(--blue); }
    .examples {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 16px;
    }
    .chip {
      background: var(--bg);
      color: var(--ink);
      border: 1px solid #cbd5e1;
      border-radius: 999px;
      padding: 6px 12px;
      font-size: 12px;
      cursor: pointer;
    }
    .chip:hover { border-color: var(--blue); color: var(--blue); }
    button.primary {
      width: 100%;
      background: var(--blue);
      color: #fff;
      border: none;
      border-radius: 10px;
      padding: 12px;
      font-size: 15px;
      font-weight: 600;
      cursor: pointer;
    }
    button.primary:hover { background: #1d4ed8; }
    .result {
      margin-top: 20px;
      padding: 16px;
      border-radius: 12px;
      background: var(--bg);
      border: 1px solid #dbeafe;
      display: none;
    }
    .topic {
      font-size: 20px;
      font-weight: 700;
      color: var(--blue);
      margin-bottom: 12px;
    }
    .bar-row {
      display: grid;
      grid-template-columns: 120px 1fr 48px;
      align-items: center;
      gap: 10px;
      font-size: 13px;
      margin-bottom: 8px;
    }
    .track {
      height: 8px;
      background: #dbeafe;
      border-radius: 999px;
      overflow: hidden;
    }
    .fill {
      height: 100%;
      background: linear-gradient(90deg, var(--blue), var(--sky));
      border-radius: 999px;
    }
  </style>
</head>
<body>
  <main class="card">
    <span class="badge">A4 · AI/ML Developer Assignment</span>
    <h1>Consistency.AI Doubt Router</h1>
    <p class="sub">
      Enter a student question below. A TF-IDF + Logistic Regression classifier routes it to
      <strong>Python basics</strong>, <strong>DSA</strong>, or <strong>Aptitude</strong>.
    </p>
    <textarea id="question" placeholder="e.g., How do I reverse a linked list?"></textarea>
    <div class="examples">
      <button class="chip" type="button" onclick="setQ('What is the difference between a list and a tuple in Python?')">Python example</button>
      <button class="chip" type="button" onclick="setQ('How does binary search find an element in O(log n)?')">DSA example</button>
      <button class="chip" type="button" onclick="setQ('A train travels 120 km in 2 hours. What is its average speed?')">Aptitude example</button>
    </div>
    <button class="primary" type="button" onclick="routeQuestion()">Route Question</button>
    <div id="result" class="result">
      <div class="topic" id="topic"></div>
      <div id="probs"></div>
    </div>
  </main>
  <script>
    function setQ(text) {
      document.getElementById('question').value = text;
    }
    async function routeQuestion() {
      const q = document.getElementById('question').value.trim();
      if (!q) return;
      const res = await fetch('/route', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: q })
      });
      const data = await res.json();
      if (!res.ok) {
        alert(data.detail || 'Error routing question');
        return;
      }
      document.getElementById('topic').textContent = 'Predicted Topic: ' + data.topic;
      const probsEl = document.getElementById('probs');
      probsEl.innerHTML = Object.entries(data.probabilities).map(([cls, pct]) => `
        <div class="bar-row">
          <span>${cls}</span>
          <div class="track"><div class="fill" style="width:${pct}%"></div></div>
          <span>${pct}%</span>
        </div>
      `).join('');
      document.getElementById('result').style.display = 'block';
    }
  </script>
</body>
</html>
"""
