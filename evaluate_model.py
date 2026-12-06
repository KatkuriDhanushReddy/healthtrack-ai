from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

from symptom_model import TRAINING_EXAMPLES


def main() -> None:
    documents = []
    labels = []
    for condition, examples in TRAINING_EXAMPLES.items():
        documents.extend(" ".join(example) for example in examples)
        labels.extend([condition] * len(examples))

    model = make_pipeline(
        CountVectorizer(binary=True),
        MultinomialNB(),
    )
    folds = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    scores = cross_val_score(model, documents, labels, cv=folds, scoring="accuracy")
    print(f"4-fold mock-data accuracy: {scores.mean():.1%}")
    print("Fold scores: " + ", ".join(f"{score:.1%}" for score in scores))
    print("This tiny synthetic-data result is a smoke check, not clinical validation.")


if __name__ == "__main__":
    main()
