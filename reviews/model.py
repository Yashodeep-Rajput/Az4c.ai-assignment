"""The trained model: TF-IDF features + logistic regression (scikit-learn).

Two separate models are trained, one for theme and one for sentiment, on the labelled rows of data/reviews.csv.
"""
from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union


def make_model():
    """Words (1-2 word phrases) plus character pieces (3-5 letters).

    The character pieces help with typos and Hinglish spellings: "thanda" and "thandaa" share most pieces, so the
    model still recognises a word it has never seen spelled that way.
    class_weight="balanced" stops the big "other" class from swallowing the smaller themes.
    """
    features = make_union(
        TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=1, sublinear_tf=True),
        TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True),
    )
    return make_pipeline(features, LogisticRegression(max_iter=3000, C=5.0, class_weight="balanced"))
