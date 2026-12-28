# Research note (one page)

## 1. What I compared

How I measured: my `data/reviews.csv` (made with my invitation email) has 1,440 reviews, 600 labelled. I kept
**150 labelled reviews aside** (25%, stratified by theme, `random_state=42`) and trained on the other 450. Because 150
is small, I also ran **5-fold cross-validation**, so every labelled review is tested once by a model that never saw it.
Everything is reproducible with `python scripts/compare.py`.

| Approach | Theme accuracy (150 hold-out / 5-fold) | Sentiment accuracy (150 hold-out / 5-fold) | Cost per 1,000 reviews (time, money) | Notes |
| --- | --- | --- | --- | --- |
| Keywords and rules (`reviews/rules.py`) | 0.89 / 0.86 | 0.89 / 0.85 | ~0.03 s, ₹0 | Word lists I wrote from reading my reviews; first problem word wins |
| Trained model: TF-IDF (words + character 3-5 grams) + logistic regression | 0.89 / 0.88 | 0.93 / 0.88 | ~0.1 s (+0.2 s training once), ₹0 | Handles typos and Hinglish spellings better |
| Model + self-training on the 840 unlabelled reviews | 0.89 / 0.88 | 0.93 / 0.88 | same | No gain, so not used |
| **Model + rules (final)** | **0.91 / 0.92** | **0.93 / 0.88** | ~0.1 s, ₹0 | Rules decide the theme when the model is unsure (< 0.5) |
| AI model (LLM) | not run | not run | — | No free model set up on my laptop in time; see section 3 |

## 2. Labels

I used only the 600 given labels and did not add my own. I tried using the 840 unlabelled reviews by
**self-training** (the model labels them, I keep only predictions with confidence > 0.8 and retrain). It did not
improve accuracy (0.882 → 0.882 theme, 0.878 → 0.875 sentiment), probably because the confident reviews are the easy
ones it already gets right. I did find wrong labels while reading, for example "the wrong shawarma came. kya bakwas
hai!!!" labelled `cold_food / positive`, "Rude!!!" labelled `late_delivery / positive`, and "food was amazing, will
order again. love it" labelled `wrong_item / neutral`. I did not fix them in the file (the README says not to edit
it). A few wrong labels hurt the model a little and also make my accuracy look a bit lower than it really is.

## 3. What I chose and why

I chose the **trained model with a rule layer**. It is the most accurate in both measurements, it costs nothing,
and it labels 2,000 reviews in well under a second on a laptop, so it can run every week with no API bill and no
data leaving the company. The rules add two things the model misses: when it is unsure about the theme, the
"first problem mentioned" rule from the README decides (this gave +3 points of theme accuracy), and sarcasm about a
problem is always negative. An LLM might read sarcasm and mixed reviews better, but for 2,000 reviews a week it adds
cost and latency, and my model is already near the noise level of the labels. I would test one if accuracy on
real reviews dropped.

## 4. Where it goes wrong

- **Two problems joined by "and"**: "App crashed during payment and waited 100 mins for my food" is labelled
  `late_delivery`, I say `app_issue`. The label follows "complains about *most*" (a 100-minute wait), but my rule
  only knows "first".
- **Borderline sentiment**: "nice packaging but hidden charges at checkout. 1 star" is labelled neutral; I say
  negative because of "1 star". "a little late but ok" can honestly be either.
- **Unusual wording**: "where is my coke?? not in bag" is `wrong_item`, but no keyword matched it before I added
  "not in bag". New phrasings that are in neither the word lists nor the training data are the main risk.

## 5. One number that shows it works

**Theme accuracy 0.91 and sentiment accuracy 0.93 on 150 labelled reviews the model never saw**
(0.92 / 0.88 averaged over 5-fold cross-validation on all 600).
