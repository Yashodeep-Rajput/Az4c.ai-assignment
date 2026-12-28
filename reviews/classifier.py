"""Theme and sentiment for TiffinRocket reviews, and the weekly report.

Method (see RESEARCH.md for why): a small trained model (TF-IDF + logistic regression, in model.py) does the
labelling; when it is unsure about the theme, the keyword rules in rules.py decide, and sarcasm is forced to negative.
The models train on the labelled rows of data/reviews.csv the first time classify() is called (about 1-2 seconds).
"""
from __future__ import annotations

import csv
from datetime import date, timedelta
from pathlib import Path

THEMES = ("late_delivery", "cold_food", "wrong_item", "rude_staff", "price", "app_issue", "other")
SENTIMENTS = ("positive", "negative", "neutral")
DATA = Path(__file__).resolve().parents[1] / "data" / "reviews.csv"

_models = None   # (theme_model, sentiment_model), trained once and then reused

# When the theme model's best guess has less than this probability, the keyword rules decide instead.
# 0.5 was the best value in 5-fold cross-validation on my labelled reviews (scripts/compare.py).
CONFIDENCE = 0.5


def load_reviews(path: str | Path = DATA) -> list[dict]:
    """Every row of reviews.csv as a dict of strings: review_id, date, text, theme, sentiment
    (theme and sentiment are "" when the review is not labelled). Done for you."""
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _get_models():
    """Train the two models on the labelled reviews, once."""
    global _models
    if _models is None:
        from .model import make_model   # imported here so `import reviews` stays fast

        rows = [r for r in load_reviews() if r["theme"] in THEMES and r["sentiment"] in SENTIMENTS]
        texts = [r["text"] for r in rows]
        theme_model = make_model().fit(texts, [r["theme"] for r in rows])
        sentiment_model = make_model().fit(texts, [r["sentiment"] for r in rows])
        _models = (theme_model, sentiment_model)
    return _models


def apply_rules(text: str, theme: str, sentiment: str, confidence: float = 1.0) -> tuple[str, str]:
    """Fix-ups on top of the model's answer.

    - If the theme model is unsure (confidence below CONFIDENCE), use the keyword rule: the problem word that
      appears first in the review. That follows the README rule "the one the customer complains about first".
    - Sarcasm ("thanks for delivering my lunch at dinner time", "wow super fast... 75 mins") about a problem is
      always negative, even when the words look happy.
    """
    from .rules import is_sarcastic, keyword_theme

    if confidence < CONFIDENCE:
        theme = keyword_theme(text)
    if is_sarcastic(text) and theme != "other":
        sentiment = "negative"
    return theme, sentiment


def classify(texts: list[str]) -> list[dict]:
    """One {"theme": str, "sentiment": str} per text, in the same order (an empty list gives []).

    theme is one of THEMES: the main problem the review is about. When a review mentions two problems, it is the
    one the customer complains about first and most. A review with no problem (praise, "it was ok", or a complaint
    that is none of the six, such as the taste) is "other".
    sentiment is one of SENTIMENTS: how the customer feels. Sarcasm counts as what they mean:
    "great, only 90 minutes late" is negative.

    We call it on a few hundred reviews you have never seen, written the same way as yours.
    """
    texts = list(texts)
    if not texts:
        return []
    theme_model, sentiment_model = _get_models()
    clean = [str(t) if t is not None else "" for t in texts]
    probs = theme_model.predict_proba(clean)
    themes = theme_model.classes_[probs.argmax(axis=1)]
    confidences = probs.max(axis=1)
    sentiments = sentiment_model.predict(clean)
    out = []
    for text, theme, sentiment, conf in zip(clean, themes, sentiments, confidences):
        theme, sentiment = apply_rules(text, str(theme), str(sentiment), float(conf))
        out.append({"theme": theme, "sentiment": sentiment})
    return out


def weekly_report(reviews: list[dict], week_start: str) -> list[dict]:
    """The top 3 problems in one week, as [{"theme": str, "count": int, "example": str}, ...].

    reviews: dicts with at least "date" ("YYYY-MM-DD") and "text". If a review already has "theme" and "sentiment"
    (both non-empty), use them as they are; otherwise classify it.
    week_start: "YYYY-MM-DD"; the week is that day and the 6 days after it. Ignore reviews outside the week.

    Count only negative reviews, and never the theme "other". Return the 3 themes with the most such reviews,
    most first (a tie goes in alphabetical order of theme); fewer if fewer themes have any. count is the number of
    those reviews; example is the text of the earliest one (by date, then by its place in the list).
    """
    first = date.fromisoformat(week_start)
    last = first + timedelta(days=6)

    # 1. Keep only this week's reviews, remembering their place in the list (for ties on the same date).
    week = [(i, r) for i, r in enumerate(reviews) if first <= date.fromisoformat(r["date"][:10]) <= last]

    # 2. Labels: use the ones given; classify the rest in one batch (much faster than one by one).
    need = [r for _, r in week if not (r.get("theme") and r.get("sentiment"))]
    guessed = iter(classify([r["text"] for r in need]))
    labelled = []
    for i, r in week:
        if r.get("theme") and r.get("sentiment"):
            theme, sentiment = r["theme"], r["sentiment"]
        else:
            g = next(guessed)
            theme, sentiment = g["theme"], g["sentiment"]
        labelled.append((r["date"][:10], i, r["text"], theme, sentiment))

    # 3. Count negative reviews per problem theme and keep the earliest one as the example.
    counts: dict[str, int] = {}
    example: dict[str, tuple] = {}
    for day, i, text, theme, sentiment in labelled:
        if sentiment != "negative" or theme == "other":
            continue
        counts[theme] = counts.get(theme, 0) + 1
        if theme not in example or (day, i) < example[theme][:2]:
            example[theme] = (day, i, text)

    top = sorted(counts, key=lambda t: (-counts[t], t))[:3]
    return [{"theme": t, "count": counts[t], "example": example[t][2]} for t in top]
