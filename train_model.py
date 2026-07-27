import csv
import sys
from pathlib import Path

import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


DATA_FILE = "sentiment_dataset.csv"
MODEL_FILE = "sentiment_model.pkl"

VALID_LABELS = {
    "Positive",
    "Neutral",
    "Negative",
}


def normalize_label(label: str) -> str:
    """Normalize different label spellings into the required three classes."""
    cleaned = " ".join(str(label).strip().lower().split())

    mapping = {
        "very positive": "Positive",
        "verypositive": "Positive",
        "positive": "Positive",
        "neutral": "Neutral",
        "negative": "Negative",
        "very negative": "Negative",
        "verynegative": "Negative",
    }

    if cleaned not in mapping:
        raise ValueError(
            f"Invalid sentiment label: {label!r}. "
            f"Allowed labels: {sorted(VALID_LABELS)}"
        )

    return mapping[cleaned]


def find_column(fieldnames: list[str], possible_names: list[str]) -> str | None:
    """Find a CSV column using common alternative names."""
    normalized = {
        " ".join(name.strip().lower().replace("_", " ").split()): name
        for name in fieldnames
    }

    for candidate in possible_names:
        key = " ".join(candidate.strip().lower().replace("_", " ").split())
        if key in normalized:
            return normalized[key]

    return None


def load_dataset(file_path: str) -> tuple[list[str], list[str]]:
    """Load feedback text and sentiment labels from a CSV file."""
    path = Path(file_path)

    if not path.exists():
        print(f"ERROR: {file_path} was not found.")
        print("Create the CSV file in the same folder as train_model.py.")
        sys.exit(1)

    texts: list[str] = []
    labels: list[str] = []

    with path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)

        if not reader.fieldnames:
            print("ERROR: The CSV file does not contain column headers.")
            sys.exit(1)

        text_column = find_column(
            reader.fieldnames,
            [
                "Feedback",
                "Feedback Text",
                "Text",
                "Review",
                "Customer Feedback",
                "Sentence",
            ],
        )

        label_column = find_column(
            reader.fieldnames,
            [
                "Sentiment",
                "Sentiment Label",
                "Label",
                "Category",
                "Class",
            ],
        )

        if text_column is None or label_column is None:
            print("ERROR: Required CSV columns were not found.")
            print("Use columns such as:")
            print("Feedback,Sentiment")
            print(f"Found columns: {reader.fieldnames}")
            sys.exit(1)

        for row_number, row in enumerate(reader, start=2):
            text = str(row.get(text_column, "")).strip()
            raw_label = str(row.get(label_column, "")).strip()

            if not text or not raw_label:
                continue

            try:
                label = normalize_label(raw_label)
            except ValueError as error:
                print(f"ERROR on CSV row {row_number}: {error}")
                sys.exit(1)

            texts.append(text)
            labels.append(label)

    if len(texts) < 15:
        print(
            "ERROR: The dataset is too small. "
            "Add at least 15 examples, with examples for all three classes."
        )
        sys.exit(1)

    missing_labels = VALID_LABELS.difference(set(labels))

    if missing_labels:
        print(
            "ERROR: The dataset must contain all three sentiment classes."
        )
        print("Missing classes:", ", ".join(sorted(missing_labels)))
        sys.exit(1)

    return texts, labels


def build_model() -> Pipeline:
    """Create a TF-IDF + LinearSVC sentiment classification pipeline."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    analyzer="word",
                    ngram_range=(1, 3),
                    min_df=1,
                    max_df=0.98,
                    sublinear_tf=True,
                    max_features=50000,
                ),
            ),
            (
                "classifier",
                CalibratedClassifierCV(
                    estimator=LinearSVC(
                        class_weight="balanced",
                        C=1.5,
                        random_state=42,
                    ),
                    cv=3,
                ),
            ),
        ]
    )


def main() -> None:
    print("=" * 65)
    print("TRAINING THREE-CLASS SENTIMENT MODEL")
    print("=" * 65)

    texts, labels = load_dataset(DATA_FILE)

    label_counts = {label: labels.count(label) for label in sorted(VALID_LABELS)}

    print("\nDataset summary:")
    for label, count in label_counts.items():
        print(f"{label:<14}: {count}")

    smallest_class = min(label_counts.values())

    if smallest_class < 2:
        print(
            "\nERROR: Every class needs at least 2 examples "
            "for stratified train/test splitting."
        )
        sys.exit(1)

    test_size = 0.20

    if len(texts) < 50:
        test_size = 0.25

    x_train, x_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=test_size,
        random_state=42,
        stratify=labels,
    )

    model = build_model()
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)

    accuracy = accuracy_score(y_test, predictions)

    ordered_labels = [
        "Negative",
        "Neutral",
        "Positive",
    ]

    print(f"\nAccuracy: {accuracy * 100:.2f}%")

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=ordered_labels,
            zero_division=0,
        )
    )

    print("Confusion matrix:")
    print(
        confusion_matrix(
            y_test,
            predictions,
            labels=ordered_labels,
        )
    )

    # Retrain on the complete dataset before saving.
    final_model = build_model()
    final_model.fit(texts, labels)

    joblib.dump(final_model, MODEL_FILE)

    print(f"\nModel saved successfully as: {MODEL_FILE}")
    print("Run the prediction program with:")
    print("python predict.py")


if __name__ == "__main__":
    main()