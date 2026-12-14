import subprocess
import sys
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

import tickets


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_TICKET_DATA = _PROJECT_ROOT / "data" / "tickets.csv"


# AI-assisted (GitHub Copilot), checked by me - AI_Log Entry 5.
class _ProbabilityModel:
    def __init__(self, classes, probabilities):
        self.classes_ = classes
        self.probabilities = probabilities

    def predict_proba(self, texts):
        assert len(texts) == 1
        return [self.probabilities]


def test_categories_and_clean_text_rules():
    assert tickets.CATEGORIES == [
        "billing",
        "installation",
        "no_connection",
        "slow_speed",
    ]
    assert (
        tickets.clean_text(" NET not working!!! Since 9AM... ")
        == "net not working since 9am"
    )
    assert tickets.clean_text("Bill: Rs.1,250??") == "bill rs 1 250"
    assert tickets.clean_text("!!!") == ""
    assert tickets.clean_text("இணையம் வேலை செய்யவில்லை") == ""


def test_build_text_model_has_exact_required_configuration():
    model = tickets.build_text_model()

    assert isinstance(model, Pipeline)
    assert list(model.named_steps) == ["tfidf", "nb"]
    vectorizer = model.named_steps["tfidf"]
    assert isinstance(vectorizer, TfidfVectorizer)
    assert vectorizer.preprocessor is tickets.clean_text
    assert vectorizer.ngram_range == (1, 2)
    assert vectorizer.stop_words is None
    assert isinstance(model.named_steps["nb"], MultinomialNB)
    assert model.named_steps["nb"].alpha == 0.1


def test_train_and_evaluate_uses_stratified_reference_split():
    data = pd.read_csv(_TICKET_DATA)

    model, metrics, X_test, y_test = tickets.train_and_evaluate(data)

    assert len(X_test) == len(y_test) == 60
    assert y_test.value_counts().sort_index().to_dict() == {
        "billing": 17,
        "installation": 12,
        "no_connection": 16,
        "slow_speed": 15,
    }
    assert metrics == {"accuracy": 0.967, "macro_f1": 0.963}
    assert list(model.classes_) == tickets.CATEGORIES


def test_top_words_reference_terms_and_alphabetical_ties():
    data = pd.read_csv(_TICKET_DATA)
    model, _, _, _ = tickets.train_and_evaluate(data)

    assert tickets.top_words(model, "no_connection", 3) == [
        "internet",
        "no",
        "no internet",
    ]
    assert tickets.top_words(model, "billing") == [
        "bill",
        "for",
        "but",
        "payment",
        "month",
    ]

    tied_model = tickets.build_text_model().fit(
        ["alpha beta", "beta alpha", "other words", "words other"],
        ["billing", "billing", "installation", "installation"],
    )
    assert tickets.top_words(tied_model, "billing", n=2) == ["alpha", "beta"]


def test_predict_ticket_returns_python_string_and_rounded_confidence():
    model = _ProbabilityModel(
        ["billing", "installation", "no_connection", "slow_speed"],
        [0.102, 0.103, 0.7946, 0.0004],
    )

    category, probability = tickets.predict_ticket(model, "complaint")

    assert category == "no_connection"
    assert type(category) is str
    assert probability == 0.79
    assert type(probability) is float


def test_predict_ticket_escalates_on_unrounded_confidence():
    model = _ProbabilityModel(
        ["billing", "installation", "no_connection"],
        [0.4999, 0.4998, 0.0003],
    )

    assert tickets.predict_ticket(model, "uncertain") == ("needs_human", 0.5)


def test_predict_ticket_accepts_confidence_equal_to_threshold():
    model = _ProbabilityModel(["billing", "slow_speed"], [0.5, 0.5])

    assert tickets.predict_ticket(model, "boundary") == ("billing", 0.5)


def test_cli_classifies_with_all_ticket_data():
    script = _PROJECT_ROOT / "tickets.py"
    completed = subprocess.run(
        [sys.executable, str(script), "hello"],
        cwd=_PROJECT_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )

    assert completed.returncode == 0
    assert completed.stdout == (
        "needs_human (0.36) - send to a support agent\n"
    )
    assert completed.stderr == ""


def test_cli_without_text_prints_usage_and_exits_one():
    script = _PROJECT_ROOT / "tickets.py"
    completed = subprocess.run(
        [sys.executable, str(script)],
        cwd=_PROJECT_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )

    assert completed.returncode == 1
    assert completed.stdout == ""
    assert completed.stderr == 'Usage: python tickets.py "<ticket text>"\n'
