"""Print the weekly report (top 3 problems) for every week in data/reviews.csv.

    python scripts/report.py              # every week
    python scripts/report.py 2026-09-28   # one week, starting that day

Only the review text and date go in: every review is classified by our own code, so this shows what the
operations manager would see on new, unlabelled reviews.
"""
from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reviews import load_reviews, weekly_report  # noqa: E402


def week_starts(rows):
    """Week starts every 7 days from the first review's date."""
    first = date.fromisoformat(min(r["date"] for r in rows))
    last = date.fromisoformat(max(r["date"] for r in rows))
    day = first
    while day <= last:
        yield day.isoformat()
        day += timedelta(days=7)


def main(argv):
    rows = [{"date": r["date"], "text": r["text"]} for r in load_reviews()]   # labels dropped on purpose
    weeks = argv[1:] or list(week_starts(rows))
    for start in weeks:
        end = (date.fromisoformat(start) + timedelta(days=6)).isoformat()
        n = sum(start <= r["date"] <= end for r in rows)
        print(f"\nWeek {start} to {end}  ({n} reviews)")
        for rank, item in enumerate(weekly_report(rows, start), 1):
            print(f"  {rank}. {item['theme']:<14} {item['count']:>3} complaints   e.g. \"{item['example']}\"")


if __name__ == "__main__":
    main(sys.argv)
