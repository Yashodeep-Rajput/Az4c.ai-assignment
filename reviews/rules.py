"""Keyword rules for theme and sentiment.

I wrote these word lists by reading my own labelled reviews (scripts/explore.py prints them).
They are used two ways:
  1. on their own, as the "keywords and rules" baseline in RESEARCH.md;
  2. as a small fix-up layer on top of the trained model (sarcasm -> negative).
"""
from __future__ import annotations

import re

# Words and short phrases that point to each theme. English, Hinglish and common typos.
THEME_WORDS: dict[str, list[str]] = {
    "late_delivery": [
        "late", "delay", "delayed", "waited", "waiting", "wait ", "forever", "still waiting", "took",
        "hours", "mins", "minutes", " min ", "roaming", "abhi tak", "nahi aaya", "time laga", "tracking showed",
        "dinner time", "speed", "fast delivery", "slow delivery", "slower than usual",
    ],
    "cold_food": [
        "cold", "thanda", "thandi", "lukewarm", "microwave", "reheat", "not even warm", "warm-ish", "freezing",
        "chilled", "fridge", "gone hard", "soggy",
    ],
    "wrong_item": [
        "wrong", "missing", "instead of", "someone else", "got biryani", "got fries", "galat", "not what i ordered",
        "mystery box", "forgot", "item missing", "half the order", "not in bag", "where is my", "no spoon",
    ],
    "rude_staff": [
        "rude", "shouted", "argued", "badtameez", "hung up", "manners", "threw", "abuse", "misbehave",
        "attitude", "refused to come", "wasn't very friendly", "not friendly", "yelled", "behaviour", "behavior",
    ],
    "price": [
        "rs ", "rs.", "₹", "price", "costly", "expensive", "mehenga", "mehnga", "overpriced", "fee", "charge",
        "value", "portion", "tiny", "deal", "cheap", "paisa", "too much money", "for students",
    ],
    "app_issue": [
        "app", "otp", "payment", "refund", "coupon", "checkout", "error", "crash", "froze", "hang", "map is stuck",
        "track my order", "login", "khul hi nahi", "deducted", "upi", "glitch", "bug", "slow today",
    ],
}

# Phrases that mean the opposite of the words around them.
SARCASM = [
    "thanks for", "love waiting", "love how", "loved my cold", "very refreshing", "amazing speed", "super fast",
    "wow so cheap", "great manners", "great value", "great, only", "nice, ice cold", "free fridge", "just what i wanted",
    "mystery box", "great job", "well done", "🙃", "👏",
]

NEGATIVE = [
    "worst", "pathetic", "bakwas", "bekaar", "bekar", "disappointed", "never ordering", "uninstall", "1 star",
    "fix this", "terrible", "horrible", "bad", "ridiculous", "not happy", "wasted", "😡", "🤬", "😤", "😞", "👎",
    "really?", "??", "rude", "cold", "late", "wrong", "missing", "crash", "froze", "error", "refused", "shouted",
    "delay", "costly", "expensive", "mehenga", "stuck", "never came", "argued", "hung up",
]
POSITIVE = [
    "love it", "loved", "perfect", "tasty", "mast", "maza", "amazing food", "great food", "delicious", "awesome",
    "thanks!", "superb", "best", "😋", "😍", "❤", "great deal", "polite", "fresh and hot", "on time",
]
NEUTRAL = [
    "ok", "okay", "average", "decent", "could be better", "chalega", "fine", "not a big deal", "will see",
    "a little", "a bit", "slightly", "😐", "🤷", "thoda",
]

# An opener like "love the biryani but ..." praises something before the real complaint.
_PRAISE_THEN_BUT = re.compile(r"^.*?\b(but|par|lekin)\b", re.IGNORECASE)


def _clean(text: str) -> str:
    return " " + re.sub(r"\s+", " ", text.lower()) + " "


def keyword_theme(text: str) -> str:
    """The theme whose keyword appears first in the review; "other" when none appears.

    "First" follows the README rule: the problem the customer complains about first is the main one.
    """
    t = _clean(text)
    best_theme, best_pos = "other", len(t) + 1
    for theme, words in THEME_WORDS.items():
        for w in words:
            pos = t.find(w)
            if pos != -1 and pos < best_pos:
                best_theme, best_pos = theme, pos
    return best_theme


def is_sarcastic(text: str) -> bool:
    t = _clean(text)
    return any(s in t for s in SARCASM)


def keyword_sentiment(text: str) -> str:
    """Count negative, positive and neutral cues; sarcasm always counts as negative."""
    t = _clean(text)
    if is_sarcastic(t):
        return "negative"
    neg = sum(w in t for w in NEGATIVE)
    pos = sum(w in t for w in POSITIVE)
    neu = sum(w in t for w in NEUTRAL)
    if neg > pos and neg >= neu:
        return "negative"
    if pos > neg and pos >= neu:
        return "positive"
    if neu > 0:
        return "neutral"
    return "negative" if keyword_theme(t) != "other" else "neutral"
