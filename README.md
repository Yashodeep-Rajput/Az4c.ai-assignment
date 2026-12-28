# AZ4C Campus Assignment, Level 2: What are customers complaining about?

This is a Level 2 assignment for AZ4C's campus drive. It should take **about 8 to 10 hours**, and you have
**3 days** to submit it. You only need free tools: Python 3.10 or newer, Git and a GitHub account. An AI model is
optional.

> **Keep the `reviews` folder and its function names as they are.** Our hidden tests run your code through
> them, so a renamed or moved folder can't be graded. Add your own files and modules around them. We grade
> one problem: if you started another level first, delete that level's folder before you hand in.

## The business

TiffinRocket (a made-up company) delivers food from local restaurants. Customers leave about 2,000 reviews a
week. Nobody has time to read them, so the same problems come back week after week: late riders, cold food,
missing items.

The operations manager wants two things:

1. Every review tagged with a **theme** (what it is about) and a **sentiment** (how the customer feels).
2. A **weekly report**: the top 3 problems this week, how many reviews complained about each, and one example
   review for each, so she knows what to fix first.

## The labels

| Theme | What it means | Example |
| --- | --- | --- |
| `late_delivery` | The order came late | "waited 90 mins for my food" |
| `cold_food` | The food arrived cold | "biryani was ice cold" |
| `wrong_item` | Wrong or missing items | "ordered momos, got fries" |
| `rude_staff` | Rude rider, restaurant or support staff | "rider shouted at me" |
| `price` | Prices, fees, value for money | "delivery charge is more than the food" |
| `app_issue` | The app, payments, coupons, refunds | "payment deducted but order not placed" |
| `other` | No problem from the list: praise, "it was ok", or a different complaint (such as the taste) | "loved the dosa 😋" |

Sentiment is `positive`, `negative` or `neutral`. Sarcasm counts as what the customer means:
"great, only 90 minutes late 👏" is `late_delivery`, `negative`. When a review has two problems, the theme is the
one the customer complains about first and most.

Real reviews are messy, and yours are too: typos, Hinglish ("khana bilkul thanda tha"), emojis, sarcasm, very short
reviews and reviews with two problems. Some reviews are honestly borderline (is "a little late but ok" neutral or
negative?), so nobody gets 100%.

## Get started

```bash
python data/generate.py --me your.email@example.com   # use the email your invitation was sent to
pip install -r requirements.txt
python -m pytest            # the sample tests: they fail until you write your code
```

`generate.py` makes **your own** `data/reviews.csv`: about 1,500 reviews over four weeks (a sample of the real volume). Only **600 are labelled**
(theme and sentiment filled in); the rest are blank. The labels were made by a busy intern, so a few may be wrong.
Please don't edit the file: we regenerate the same file from your email. If you label more reviews yourself, keep
them in a file of your own and say so in RESEARCH.md.

## Step 1: Research first (RESEARCH.md)

Before you build, compare at least two of these on your labelled data, and fill in `RESEARCH.md` (one page):

- **Keywords and rules**: lists of words per theme ("late", "thanda", "rude"...) and simple rules.
- **A small trained model**: for example Naive Bayes or logistic regression on word counts (scikit-learn is fine,
  or write it yourself).
- **An AI model** (optional): `reviews/llm.py` is ready to call any OpenAI-compatible model, such as Ollama on
  your laptop (free) or Azure for Students.

For each one, report **theme accuracy**, **sentiment accuracy** and the **cost per 1,000 reviews** (time and money).
Measure accuracy on labelled reviews the method did **not** learn from (keep some aside). Also say how you used the
900 unlabelled reviews, if you did: that is part of the research.

## Step 2: Build it

Write the two functions in `reviews/classifier.py`. Each docstring says exactly what it must do.

| Function | What it does |
| --- | --- |
| `classify(texts)` | One `{"theme": ..., "sentiment": ...}` per text, same order |
| `weekly_report(reviews, week_start)` | The top 3 negative themes in that week: `[{"theme", "count", "example"}, ...]` |

`from reviews import classify, weekly_report` must keep working: we call these on reviews you have never seen.
Your code may train when it starts (from `data/reviews.csv`) or load a model file you commit. If you use an AI model,
read the settings from the environment (`llm.py` does): we run it with our own model, so every student is scored
the same way. Write **your own tests** in `tests/` for the cases you found tricky. We read them.

Then add a small script or notebook that prints the weekly report for each week of your data.

## Deliverables

1. A **public GitHub repository** with your code, `RESEARCH.md` and this README.
2. Replace "Your notes" below with: how to run your code; what was hard and how you solved it; what you would
   improve with more time; and an honest note on **how you used AI tools** (ChatGPT, Copilot or others). Using them
   is allowed. Be honest: it counts.
3. A **video of at most 5 minutes** (screen and voice): run your code, show this week's report, and explain one design
   choice in your own words (for example why you picked your method, or how you handle sarcasm). Upload it unlisted to
   YouTube, Loom or Google Drive.

Send the repository link and the video link with the submit link in your invitation email, before the deadline.

## How we score

| Part | Points |
| --- | --- |
| Hidden checks on 300 reviews you have not seen: theme accuracy (20), sentiment accuracy (15), the weekly report (15) | 50 |
| RESEARCH.md: a fair comparison, a clear choice, honest numbers | 15 |
| Video | 15 |
| Code quality | 10 |
| Your own tests | 5 |
| README and AI note | 5 |

Accuracy points come in steps, so a partial solution still earns points. Level 2 adds a bonus of 5.
Working code you understand beats clever code you can't explain. Good luck.

## Your notes

### How to run it

```bash
python data/generate.py --me yashodeep.rajput05@gmail.com   # makes data/reviews.csv (not in the repo)
pip install -r requirements.txt                              # pytest, scikit-learn, numpy
python -m pytest                                             # 24 tests: the 4 samples + my own
python scripts/report.py                                     # weekly report for every week of my data
python scripts/report.py 2026-09-28                          # one week
python scripts/compare.py                                    # the numbers in RESEARCH.md
python scripts/explore.py                                    # first look at the data
```

```python
from reviews import classify, weekly_report
classify(["great, only 90 minutes late 👏"])   # [{'theme': 'late_delivery', 'sentiment': 'negative'}]
```

**How it works.** `reviews/model.py` trains two small models (theme and sentiment) on the 600 labelled reviews the
first time `classify` is called (about 0.2 seconds). Each turns a review into TF-IDF features from words and from
3-5 letter pieces, so typos ("colld") and Hinglish spellings still match, and logistic regression picks the label.
`reviews/rules.py` has keyword lists I wrote from my own reviews. If the theme model is less than 50% sure, the
keyword rule decides (the first problem word in the review wins), and sarcasm about a problem is always negative.
`weekly_report` keeps the 7 days from `week_start`, uses the given labels or classifies the rest in one batch,
counts negative non-"other" reviews per theme, and returns the top 3 with the earliest review as the example.

### What was hard and how I solved it

- **Sarcasm** ("wow super fast delivery... just 75 mins"): happy words, negative meaning. I added a list of sarcasm
  cues ("thanks for", "super fast", "very refreshing", 👏, 🙃) that force the sentiment to negative.
- **Typos and Hinglish** ("thanda", "badtameezi", "hnag ho gaya"): plain word counts miss them, so the model also
  uses character pieces.
- **Two problems in one review**: the README says the first and main one counts. The model learns this from the
  labels; when it is unsure, the "first problem word" rule decides. That added about 3 points of theme accuracy.
- **Wrong labels from the intern**: I found some (listed in RESEARCH.md). I did not edit the data; I measured with
  5-fold cross-validation as well so one unlucky split does not decide my choice.
- **A fair comparison**: I kept 150 labelled reviews aside that no method trained on.

### What I would improve with more time

- Fix the wrong labels in a separate file of my own and label ~200 more reviews, especially two-problem reviews.
- Handle "complains about *most*" (e.g. "app crashed and waited 100 mins"), not just "first".
- Try a small LLM through `reviews/llm.py` (Ollama) only for reviews where the model is unsure, and compare cost.
- Show the weekly report as a simple web page or email for the operations manager.

### How I used AI tools

I used **Claude (Anthropic)** a lot in this assignment, and I want to be clear about it. Claude read the
assignment with me, explained the steps, and **wrote most of the code**: the classifier, the keyword rules, the
comparison and report scripts, the tests, and first drafts of RESEARCH.md and these notes. My part was setting up
the repository and data, running everything on my laptop, reading the reviews and the code until I understood
each part, checking the numbers, and deciding what to submit. I can explain every function, and the video is
recorded by me in my own words.
