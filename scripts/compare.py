"""Compare the methods fairly on labelled reviews they did not learn from (the numbers in RESEARCH.md).

    python scripts/compare.py

Two measurements:
  A. Hold-out: 75% of the 600 labelled reviews to train, 25% (150) kept aside to test (stratified by theme,
     random_state=42). Each method sees the 150 test reviews only once, at the end.
  B. 5-fold cross-validation: every labelled review is tested exactly once, by a model that did not train on it.
     This gives a steadier number than one split of 150.
The keyword rules learn nothing from the labels, so they are just scored on the same test reviews.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from sklearn.model_selection import StratifiedKFold, train_test_split  # noqa: E402

from reviews.classifier import apply_rules, load_reviews  # noqa: E402
from reviews.model import make_model  # noqa: E402
from reviews.rules import keyword_sentiment, keyword_theme  # noqa: E402

METHODS = ["Keywords and rules", "TF-IDF + logistic regression", "Model + self-training on unlabelled",
           "Model + rules (final)"]


def run_methods(train_x, train_t, train_s, test_x, unlabelled):
    """Predictions of every method on test_x, plus seconds spent predicting (not training)."""
    out = {}
    t0 = time.perf_counter()
    out[METHODS[0]] = ([keyword_theme(x) for x in test_x], [keyword_sentiment(x) for x in test_x],
                       time.perf_counter() - t0)

    tm = make_model().fit(train_x, train_t)
    sm = make_model().fit(train_x, train_s)
    t0 = time.perf_counter()
    probs = tm.predict_proba(test_x)
    mt = list(tm.classes_[probs.argmax(axis=1)])
    ms = list(sm.predict(test_x))
    model_sec = time.perf_counter() - t0
    out[METHODS[1]] = (mt, ms, model_sec)

    # Self-training: label the unlabelled reviews with the model, keep only the confident ones (> 0.8),
    # retrain on labelled + those, and predict again.
    pu = tm.predict_proba(unlabelled)
    keep = pu.max(axis=1) > 0.8
    tm2 = make_model().fit(list(train_x) + list(unlabelled[keep]), list(train_t) + list(tm.classes_[pu.argmax(1)][keep]))
    pus = sm.predict_proba(unlabelled)
    keep_s = pus.max(axis=1) > 0.8
    sm2 = make_model().fit(list(train_x) + list(unlabelled[keep_s]),
                           list(train_s) + list(sm.classes_[pus.argmax(1)][keep_s]))
    t0 = time.perf_counter()
    out[METHODS[2]] = (list(tm2.predict(test_x)), list(sm2.predict(test_x)), time.perf_counter() - t0)

    t0 = time.perf_counter()
    fixed = [apply_rules(x, t, s, c) for x, t, s, c in zip(test_x, mt, ms, probs.max(axis=1))]
    out[METHODS[3]] = ([f[0] for f in fixed], [f[1] for f in fixed], model_sec + time.perf_counter() - t0)
    return out


def acc(pred, gold):
    return float(np.mean([p == g for p, g in zip(pred, gold)]))


def main():
    every = load_reviews()
    rows = [r for r in every if r["theme"] and r["sentiment"]]
    unlabelled = np.array([r["text"] for r in every if not r["theme"]])
    X = np.array([r["text"] for r in rows])
    T = np.array([r["theme"] for r in rows])
    S = np.array([r["sentiment"] for r in rows])
    print(f"{len(rows)} labelled reviews, {len(unlabelled)} unlabelled\n")

    # A. Hold-out of 150
    tr, te = train_test_split(np.arange(len(rows)), test_size=0.25, random_state=42, stratify=T)
    res = run_methods(X[tr], T[tr], S[tr], X[te], unlabelled)
    print(f"A. Hold-out: trained on {len(tr)}, tested on {len(te)} it never saw")
    print(f"   {'Method':38} {'theme':>6} {'sent.':>6}  ms per 1,000 reviews")
    for name in METHODS:
        t, s, sec = res[name]
        print(f"   {name:38} {acc(t, T[te]):6.3f} {acc(s, S[te]):6.3f}  {sec / len(te) * 1e6:8.1f}")

    # B. 5-fold cross-validation
    scores = {n: ([], []) for n in METHODS}
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, T):
        res_cv = run_methods(X[tr], T[tr], S[tr], X[te], unlabelled)
        for name in METHODS:
            scores[name][0].append(acc(res_cv[name][0], T[te]))
            scores[name][1].append(acc(res_cv[name][1], S[te]))
    print("\nB. 5-fold cross-validation (mean over the 5 test folds of 120)")
    for name in METHODS:
        print(f"   {name:38} {np.mean(scores[name][0]):6.3f} {np.mean(scores[name][1]):6.3f}")

    t0 = time.perf_counter()
    make_model().fit(X, T)
    make_model().fit(X, S)
    print(f"\nTraining both models on all 600 takes {time.perf_counter() - t0:.2f} s; money cost is 0 (laptop CPU).")

    print("\nSome hold-out mistakes of the final method:")
    final_t, final_s, _ = res[METHODS[3]]
    te = train_test_split(np.arange(len(rows)), test_size=0.25, random_state=42, stratify=T)[1]
    shown = 0
    for i, ft, fs in zip(te, final_t, final_s):
        if (ft, fs) != (T[i], S[i]) and shown < 15:
            print(f"   label={T[i]}/{S[i]}  got={ft}/{fs}  | {X[i][:95]}")
            shown += 1


if __name__ == "__main__":
    main()
