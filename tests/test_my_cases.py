"""My own tests: the cases I found tricky while reading my reviews."""
import pytest

from reviews import THEMES, classify, weekly_report
from reviews.rules import is_sarcastic, keyword_sentiment, keyword_theme


def one(text):
    return classify([text])[0]


# ---------- classify ----------

@pytest.mark.parametrize("text, theme", [
    ("wow super fast delivery... just 75 mins. amazing service", "late_delivery"),
    ("thanks for delivering my lunch at dinner time", "late_delivery"),
    ("loved my cold momos, very refreshing", "cold_food"),
])
def test_sarcasm_is_negative(text, theme):
    got = one(text)
    assert got == {"theme": theme, "sentiment": "negative"}


@pytest.mark.parametrize("text, theme", [
    ("khana bilkul thanda tha", "cold_food"),
    ("abhi tak nahi aaya, 90 min ho gaye", "late_delivery"),
    ("rider ne badtameezi ki", "rude_staff"),
    ("app hang ho gaya at payment", "app_issue"),
])
def test_hinglish(text, theme):
    assert one(text)["theme"] == theme


def test_typos_still_work():
    # "colld" and "lte" are typos the char n-grams should still catch
    assert one("fries were colld and limp")["theme"] == "cold_food"


def test_praise_is_other_and_positive():
    assert one("bhai. pizza was perfect. love it 😋") == {"theme": "other", "sentiment": "positive"}


def test_taste_complaint_is_other_not_a_problem_theme():
    # taste is not one of the six problems
    assert one("bekaar taste. kya bakwas hai!!")["theme"] == "other"


def test_mild_review_is_neutral():
    assert one("average taste. ok")["sentiment"] == "neutral"


def test_two_problems_first_one_wins():
    got = one("cant track my order, map is stuck. also it was cold")
    assert got["theme"] == "app_issue"


def test_odd_inputs_do_not_crash():
    got = classify(["", "!!!", "😡😡😡", "a" * 2000])
    assert len(got) == 4 and all(g["theme"] in THEMES for g in got)


# ---------- keyword rules ----------

def test_keyword_theme_picks_the_first_problem_mentioned():
    assert keyword_theme("food was cold and the rider was rude") == "cold_food"
    assert keyword_theme("rider was rude and food was cold") == "rude_staff"
    assert keyword_theme("loved the dosa") == "other"


def test_keyword_sentiment_and_sarcasm():
    assert is_sarcastic("great manners, rider threw my food at the gate")
    assert not is_sarcastic("rider was polite")
    assert keyword_sentiment("worst order ever 😡") == "negative"


# ---------- weekly_report ----------

def r(day, text, theme="", sentiment=""):
    return {"date": f"2026-10-{day:02d}", "text": text, "theme": theme, "sentiment": sentiment}


def test_report_tie_goes_alphabetical_and_max_three():
    reviews = [r(5, "a", "price", "negative"), r(5, "b", "app_issue", "negative"),
               r(6, "c", "wrong_item", "negative"), r(6, "d", "cold_food", "negative")]
    got = weekly_report(reviews, "2026-10-05")
    assert [x["theme"] for x in got] == ["app_issue", "cold_food", "price"]
    assert all(x["count"] == 1 for x in got)


def test_report_week_is_seven_days_inclusive():
    reviews = [r(4, "day before", "price", "negative"), r(5, "first day", "price", "negative"),
               r(11, "last day", "price", "negative"), r(12, "day after", "price", "negative")]
    assert weekly_report(reviews, "2026-10-05") == [{"theme": "price", "count": 2, "example": "first day"}]


def test_report_example_is_earliest_then_list_order():
    reviews = [r(7, "later", "cold_food", "negative"), r(6, "same day 1", "cold_food", "negative"),
               r(6, "same day 2", "cold_food", "negative")]
    assert weekly_report(reviews, "2026-10-05")[0]["example"] == "same day 1"


def test_report_classifies_unlabelled_reviews():
    reviews = [r(5, "food was ice cold"), r(6, "biryani arrived cold and soggy"), r(6, "loved it, perfect 😋")]
    assert weekly_report(reviews, "2026-10-05") == [
        {"theme": "cold_food", "count": 2, "example": "food was ice cold"}]


def test_report_empty_week():
    assert weekly_report([r(1, "x", "price", "negative")], "2026-10-05") == []
