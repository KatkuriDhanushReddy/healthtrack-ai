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
    splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    folds = list(splitter.split(documents, labels))
    scores = cross_val_score(model, documents, labels, cv=folds, scoring="accuracy")
    fold_sizes = [len(test_indices) for _, test_indices in folds]
    weighted_accuracy = sum(
        score * size for score, size in zip(scores, fold_sizes)
    ) / sum(fold_sizes)
    print(f"3-fold mock-data accuracy (sample-weighted): {weighted_accuracy:.1%}")
    print("Fold scores: " + ", ".join(f"{score:.1%}" for score in scores))
    print("This tiny synthetic-data result is a smoke check, not clinical validation.")


if __name__ == "__main__":
    main()
