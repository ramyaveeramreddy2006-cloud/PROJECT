# A4 — Consistency.AI doubt router

Classifies a student's question as `Python basics`, `DSA`, or `Aptitude`. The labelled CSV contains 72 original examples (24 per topic). This is a small demonstration dataset, not a production training corpus.

## Run it

From this folder, create and activate a virtual environment, then install the dependencies:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Run a prediction:

```powershell
python router.py "How do I reverse a linked list?"
```

Open `doubt_router.ipynb` in Jupyter and run all cells to see the held-out evaluation, confusion matrix, error examples, and callable `route(question)` function. `router.py` also exposes `route(question)` for use from another Python module.

## Evaluation

The notebook uses a reproducible, stratified 75/25 train/test split (random state 42). The test set has 18 questions, six per class. Accuracy and the confusion matrix are calculated only on the held-out test set; the model is then refit on all 72 labelled examples for the final `route` helper.

Observed held-out accuracy: **0.611 (11/18 correct)**. Confusion matrix, with rows as actual labels and columns as predicted labels in the order Aptitude, DSA, Python basics:

```text
                 predicted
actual          Aptitude  DSA  Python basics
Aptitude              6    0              0
DSA                   1    3              2
Python basics         0    4              2
```

Three actual mistakes from this split:

| Question | Actual | Predicted | Likely reason |
| --- | --- | --- | --- |
| What does O(n log n) mean for a sorting algorithm? | DSA | Python basics | The training examples contain several Python questions about sorting lists; the model may weigh “sorting” more than the algorithmic complexity notation. |
| What is a heap and how does a priority queue use it? | DSA | Python basics | “Queue” overlaps with beginner programming language, while the small corpus has few examples teaching heap/priority-queue vocabulary. |
| What is dynamic programming and when is memoization useful? | DSA | Aptitude | “Programming” and numerical problem-solving language appear across labels; this TF-IDF model has little phrase-level context for distinguishing algorithm design from aptitude. |
|
These explanations are hypotheses about the errors, not additional measured results. The 61.1% score is weak, and 18 test examples make it noisy; the model needs a broader dataset before real use.

## Limits and next steps

The sample is small and written by one person, so its language and coverage are narrow. A held-out split of 18 examples gives a noisy estimate and does not establish real-world quality. TF-IDF misses meaning when students phrase a question differently or mix topics. Next I would collect consented, anonymized questions from more students, label them with a clear rubric and a second reviewer, add out-of-scope detection and confidence thresholds, and evaluate on a larger time-separated set before deployment.
