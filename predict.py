import re
import sys
from typing import Iterable

import joblib


MODEL_FILE = "sentiment_model.pkl"

VALID_LABELS = {
    "Positive",
    "Neutral",
    "Negative",
}


# ============================================================
# BASIC TEXT HELPERS
# ============================================================

def normalize_text(text: str) -> str:
    """Normalize text while preserving useful sentiment words."""
    text = str(text).lower().strip()

    contractions = {
        "isn't": "is not",
        "wasn't": "was not",
        "aren't": "are not",
        "weren't": "were not",
        "don't": "do not",
        "doesn't": "does not",
        "didn't": "did not",
        "can't": "cannot",
        "couldn't": "could not",
        "wouldn't": "would not",
        "shouldn't": "should not",
        "won't": "will not",
        "hasn't": "has not",
        "haven't": "have not",
        "hadn't": "had not",
    }

    for old_text, new_text in contractions.items():
        text = text.replace(old_text, new_text)

    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


def contains_phrase(text: str, phrase: str) -> bool:
    """Match a complete word or phrase."""
    pattern = r"\b" + re.escape(phrase.lower()) + r"\b"
    return re.search(pattern, text.lower()) is not None


def count_matches(text: str, items: Iterable[str]) -> int:
    """Count unique sentiment words or phrases found in text."""
    return sum(1 for item in items if contains_phrase(text, item))


# ============================================================
# SENTIMENT VOCABULARY
# ============================================================

POSITIVE_PHRASES = {
    "absolutely amazing",
    "absolutely excellent",
    "absolutely fantastic",
    "absolutely wonderful",
    "absolutely perfect",
    "extremely amazing",
    "extremely excellent",
    "highly recommend",
    "exceeded my expectations",
    "exceeded all expectations",
    "best purchase",
    "best product",
    "best service",
    "best experience",
    "life changing",
    "outstanding quality",
    "fantastic service",
    "excellent experience",
    "perfect product",
    "could not be happier",
    "very very good",
    "hands down the best",
    "very good",
    "very helpful",
    "very useful",
    "good quality",
    "works well",
    "easy to use",
    "worth buying",
    "happy with",
    "satisfied with",
    "useful advice",
    "practical tips",
    "practical advice",
    "valuable guidance",
    "good experience",
    "helpful suggestions",
    "would recommend",
}

POSITIVE_WORDS = {
    "amazing",
    "excellent",
    "fantastic",
    "wonderful",
    "outstanding",
    "exceptional",
    "perfect",
    "superb",
    "brilliant",
    "incredible",
    "phenomenal",
    "terrific",
    "good",
    "helpful",
    "useful",
    "happy",
    "satisfied",
    "nice",
    "reliable",
    "effective",
    "valuable",
    "practical",
    "beneficial",
    "enjoyed",
    "love",
    "like",
    "recommend",
    "tasty",
    "delicious",
    "yummy",
    "flavorful",
    "flavourful",
    "fresh",
    "hot",
    "warm",
    "great",
    "awesome",
    "impressive",
    "pleasant",
    "quick",
    "fast",
    "smooth",
    "comfortable",
    "cool",
    "neat",
    "lovely",
    "fabulous",
    "marvelous",
    "solid",
    "delightful",
    "enjoyable",
    "best",
    "better",
    "glad",
    "pleased",
    "grateful",
    "positive",
    "worth",
    "recommended",
    "premium",
    "satisfying",
    "extraordinary",
    "remarkable",
    "stunning",
    "gorgeous",
    "magnificent",
    "splendid",
    "flawless",
}

NEGATIVE_PHRASES = {
    "absolutely terrible",
    "absolutely horrible",
    "absolutely awful",
    "extremely terrible",
    "extremely horrible",
    "extremely awful",
    "completely useless",
    "completely unacceptable",
    "waste of money",
    "total waste",
    "complete waste",
    "ripped off",
    "rip off",
    "nothing like the pictures",
    "nothing like advertised",
    "false advertising",
    "worst product",
    "worst service",
    "worst experience",
    "complete disaster",
    "total disaster",
    "never buying again",
    "never purchase again",
    "do not buy",
    "horrible experience",
    "terrible experience",
    "extremely disappointed",
    "completely disappointed",
    "not good",
    "not great",
    "not excellent",
    "not amazing",
    "not helpful",
    "not useful",
    "not satisfied",
    "poor quality",
    "low quality",
    "poor service",
    "bad experience",
    "does not work",
    "not working",
    "do not recommend",
    "did not like",
    "arrived damaged",
    "stopped working",
    "not worth it",
    "not worth the money",
    "feels cheap",
    "looks cheap",
    "cheap material",
    "poorly made",
    "very disappointing",
}

NEGATIVE_WORDS = {
    "worst",
    "horrible",
    "terrible",
    "awful",
    "disgusting",
    "disgust",
    "fraud",
    "scam",
    "useless",
    "defective",
    "disaster",
    "nightmare",
    "unacceptable",
    "pathetic",
    "horrendous",
    "revolting",
    "bad",
    "poor",
    "cheap",
    "dislike",
    "hate",
    "broken",
    "damaged",
    "dirty",
    "slow",
    "unhappy",
    "disappointed",
    "disappoint",
    "frustrated",
    "frustrate",
    "misleading",
    "unreliable",
    "faulty",
    "complaint",
    "annoying",
    "inferior",
    "unpleasant",
    "worse",
    "sad",
    "angry",
    "upset",
    "rude",
    "worthless",
    "negative",
    "junk",
    "garbage",
    "boring",
    "overpriced",
    "shit",
    "crap",
    "sucks",
    "suck",
    "lousy",
    "rubbish",
    "trash",
    "stupid",
    "nonsense",
    "ugly",
}

NEGATION_WORDS = {
    "not",
    "never",
    "no",
    "hardly",
    "barely",
    "cannot",
    "neither",
    "nor",
}

INTENSIFIERS = {
    "absolutely",
    "completely",
    "extremely",
    "totally",
    "incredibly",
    "highly",
    "deeply",
    "really",
    "very",
}

POSITIVE_NEGATION_TARGETS = (
    POSITIVE_WORDS
    | {"best", "awesome", "impressive"}
)

NEGATIVE_NEGATION_TARGETS = (
    NEGATIVE_WORDS
    | {"worse"}
)

NEUTRAL_WORDS = {
    "okay",
    "ok",
    "average",
    "fine",
    "decent",
    "moderate",
    "ordinary",
    "normal",
    "standard",
    "typical",
    "acceptable",
    "mediocre",
    "neutral",
    "fair",
    "passable",
    "usual",
    "regular",
    "okayish",
    "alright",
    "reasonable",
    "medium",
    "basic",
    "simple",
    "meh",
}

NEUTRAL_FACTUAL_PHRASES = {
    "package arrived today",
    "package arrived yesterday",
    "order arrived today",
    "order arrived yesterday",
    "product arrived today",
    "item arrived today",
    "received the package",
    "received the order",
    "order was delivered",
    "package was delivered",
    "item was delivered",
    "product was delivered",
    "delivery was completed",
    "order placed",
    "package shipped",
    "order shipped",
    "item shipped",
    "delivery scheduled",
    "payment completed",
    "payment received",
    "order confirmed",
    "package is in transit",
    "delivery is tomorrow",
}


# ============================================================
# NEGATION AND CLAUSE ANALYSIS
# ============================================================

def has_negated_target(text: str, targets: set[str], window: int = 4) -> bool:
    """Detect a negation shortly before a sentiment word."""
    words = normalize_text(text).split()

    for index, word in enumerate(words):
        if word not in targets:
            continue

        start_index = max(0, index - window)
        previous_words = words[start_index:index]

        if any(previous_word in NEGATION_WORDS for previous_word in previous_words):
            return True

    return False


def sentiment_scores(text: str) -> dict[str, int]:
    """Calculate rule scores for positive and negative directions."""
    normalized = normalize_text(text)

    positive = (
        count_matches(normalized, POSITIVE_PHRASES)
        + count_matches(normalized, POSITIVE_WORDS)
    )

    negative = (
        count_matches(normalized, NEGATIVE_PHRASES)
        + count_matches(normalized, NEGATIVE_WORDS)
    )

    neutral = count_matches(normalized, NEUTRAL_WORDS)

    return {
        "positive": positive,
        "negative": negative,
        "neutral": neutral,
    }


def classify_clause(text: str) -> str | None:
    """Classify a clause using explicit rules. Return None when unclear."""
    normalized = normalize_text(text)

    if not normalized:
        return None

    negated_positive = has_negated_target(
        normalized,
        POSITIVE_NEGATION_TARGETS,
    )

    negated_negative = has_negated_target(
        normalized,
        NEGATIVE_NEGATION_TARGETS,
    )

    negated_neutral = has_negated_target(
        normalized,
        NEUTRAL_WORDS,
    )

    # "not okay", "not fine" express dissatisfaction.
    if negated_neutral and not negated_negative:
        return "Negative"

    if negated_positive and not negated_negative:
        return "Negative"

    if negated_negative and not negated_positive:
        return "Positive"

    scores = sentiment_scores(normalized)

    positive = scores["positive"]
    negative = scores["negative"]
    neutral = scores["neutral"]

    if positive > 0 and negative > 0:
        return "Neutral"

    if negative >= 1:
        return "Negative"

    if positive >= 1:
        return "Positive"

    if neutral >= 1:
        return "Neutral"

    return None


# ============================================================
# FINAL THREE-CLASS PREDICTION
# ============================================================

def apply_sentiment_rules(original_text: str, raw_ml_prediction: str) -> str:
    """
    Return exactly one of: Positive, Neutral, Negative.
    """
    text = normalize_text(original_text)

    # Clearly factual statements with no opinion.
    if any(contains_phrase(text, phrase) for phrase in NEUTRAL_FACTUAL_PHRASES):
        scores = sentiment_scores(text)

        if sum(scores.values()) == 0:
            return "Neutral"

    # Handle contrast sentences as mixed sentiment.
    contrast_markers = [" but ", " however ", " although ", " though ", " yet "]

    for marker in contrast_markers:
        if marker in f" {text} ":
            before, after = f" {text} ".split(marker, 1)

            before_result = classify_clause(before.strip())
            after_result = classify_clause(after.strip())

            if before_result == "Positive" and after_result == "Negative":
                return "Negative"

            if before_result == "Negative" and after_result == "Positive":
                return "Positive"

            if after_result is not None:
                return after_result

            if before_result is not None:
                return before_result

    rule_prediction = classify_clause(text)

    if rule_prediction is not None:
        return rule_prediction

    # No sentiment vocabulary and no negation were found. Such text is
    # factual/neutral, so trust the rules over the ML model, which tends to
    # force plain statements into Positive or Negative.
    scores = sentiment_scores(text)

    if sum(scores.values()) == 0:
        return "Neutral"

    # Keep the trained model result when no clear rule applies.
    prediction = str(raw_ml_prediction).strip()

    if prediction not in VALID_LABELS:
        return "Neutral"

    return prediction


# ============================================================
# LOAD MODEL
# ============================================================

try:
    model = joblib.load(MODEL_FILE)

except FileNotFoundError:
    print(f"ERROR: {MODEL_FILE} was not found.")
    print("Run this command first:")
    print("python train_model.py")
    sys.exit(1)

except Exception as error:
    print("ERROR: Unable to load the trained model.")
    print(error)
    sys.exit(1)


# ============================================================
# PREDICTION HELPER
# ============================================================

def predict_sentiment(feedback: str) -> tuple[str, float]:
    """Return (final_sentiment, confidence) for a piece of feedback."""
    raw_ml_prediction = str(model.predict([feedback])[0])

    ml_confidence: float | None = None
    class_probabilities: dict[str, float] = {}

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba([feedback])[0]
        classes = list(model.classes_)
        class_probabilities = {
            str(label): float(prob) for label, prob in zip(classes, probabilities)
        }
        ml_confidence = float(max(probabilities))

    final_prediction = apply_sentiment_rules(feedback, raw_ml_prediction)

    if final_prediction == raw_ml_prediction and ml_confidence is not None:
        confidence = ml_confidence
    elif final_prediction in class_probabilities:
        # Rule override — trust the rule but floor the confidence.
        confidence = max(class_probabilities[final_prediction], 0.75)
    else:
        confidence = 0.75

    return final_prediction, confidence


# ============================================================
# MAIN PROGRAM
# ============================================================

def main() -> None:
    print("=" * 65)
    print("CUSTOMER FEEDBACK SENTIMENT ANALYSIS")
    print("=" * 65)

    while True:
        feedback = input(
            "\nEnter Feedback (type exit to quit): "
        ).strip()

        if feedback.lower() == "exit":
            print("\nProgram ended.")
            break

        if not feedback:
            print("\nPlease enter valid customer feedback.")
            continue

        processed_text = normalize_text(feedback)

        if not processed_text:
            print("\nThe feedback does not contain readable text.")
            continue

        final_prediction, confidence = predict_sentiment(feedback)

        predicted_sentiment = final_prediction

        print("\nProcessed Text      :", processed_text)
        print("Predicted Sentiment :", predicted_sentiment)
        print(f"Confidence Score    : {confidence * 100:.2f}%")


if __name__ == "__main__":
    main()
