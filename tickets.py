import re
import sys

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


CATEGORIES = ["billing", "installation", "no_connection", "slow_speed"]


# AI-assisted (GitHub Copilot), checked by me - AI_Log Entry 5.
def clean_text(text):
    """Normalize text using only the assessment's specified character rules."""
    text = re.sub(r"[^a-z0-9 ]", " ", text.lower())
    return re.sub(r" +", " ", text).strip()


# AI-assisted (GitHub Copilot), checked by me - AI_Log Entry 5.
def build_text_model():
    """Create the required TF-IDF and Multinomial Naive Bayes pipeline."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    preprocessor=clean_text,
                    ngram_range=(1, 2),
                ),
            ),
            ("nb", MultinomialNB(alpha=0.1)),
        ]
    )


# AI-assisted (GitHub Copilot), checked by me - AI_Log Entry 5.
def train_and_evaluate(df):
    """Train on a stratified split and return model, metrics, and test rows."""
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"],
        df["category"],
        test_size=0.25,
        stratify=df["category"],
        random_state=42,
    )
    model = build_text_model()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "accuracy": round(accuracy_score(y_test, predictions), 3),
        "macro_f1": round(
            f1_score(y_test, predictions, average="macro"), 3
        ),
    }
    return model, metrics, X_test, y_test


# AI-assisted (GitHub Copilot), checked by me - AI_Log Entry 5.
def top_words(model, category, n=5):
    """Return category terms ranked by learned Naive Bayes log probability."""
    nb = model.named_steps["nb"]
    class_index = list(nb.classes_).index(category)
    feature_names = model.named_steps["tfidf"].get_feature_names_out()
    log_probabilities = nb.feature_log_prob_[class_index]
    ranked = sorted(
        zip(feature_names, log_probabilities),
        key=lambda item: (-item[1], item[0]),
    )
    return [word for word, _ in ranked[:n]]


# AI-assisted (GitHub Copilot), checked by me - AI_Log Entry 5.
def predict_ticket(model, text, min_confidence=0.5):
    """Predict a category, escalating low-confidence tickets to a human."""
    probabilities = model.predict_proba([text])[0]
    best_index = max(range(len(probabilities)), key=probabilities.__getitem__)
    confidence = float(probabilities[best_index])
    category = str(model.classes_[best_index])
    if confidence < min_confidence:
        category = "needs_human"
    return category, round(confidence, 2)


# AI-assisted (GitHub Copilot), checked by me - AI_Log Entry 5.
def main(argv=None):
    """Train on all supplied tickets and classify one complaint."""
    arguments = sys.argv[1:] if argv is None else list(argv)
    if len(arguments) != 1:
        print('Usage: python tickets.py "<ticket text>"', file=sys.stderr)
        return 1

    tickets = pd.read_csv("data/tickets.csv")
    model = build_text_model()
    model.fit(tickets["text"], tickets["category"])
    category, probability = predict_ticket(model, arguments[0])
    if category == "needs_human":
        print(f"needs_human ({probability:.2f}) - send to a support agent")
    else:
        print(f"{category} ({probability:.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
