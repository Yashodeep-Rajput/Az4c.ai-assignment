"""First look at the data: how many reviews, how the labels are spread, and examples of each theme.

    python scripts/explore.py
"""
from __future__ import annotations

import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reviews import load_reviews  # noqa: E402

rows = load_reviews()
labelled = [r for r in rows if r["theme"]]
print(f"{len(rows)} reviews, {len(labelled)} labelled, dates {rows[0]['date']} to {rows[-1]['date']}")
print("themes:    ", Counter(r["theme"] for r in labelled).most_common())
print("sentiments:", Counter(r["sentiment"] for r in labelled).most_common())

random.seed(1)
for theme in sorted({r["theme"] for r in labelled}):
    print(f"\n== {theme}")
    for r in random.sample([x for x in labelled if x["theme"] == theme], 6):
        print(f"   {r['sentiment']:<8} | {r['text'][:100]}")
