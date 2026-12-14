import json

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import prep
import train


# AI-assisted (GitHub Copilot), checked by me - AI_Log Entry 4.
class _FixedPredictions:
    def __init__(self, predictions):
        self.predictions = predictions

    def predict(self, features):
        assert len(features) == len(self.predictions)
        return self.predictions


def _raw_customer_row(customer_id, index):
    churned = "Yes" if index % 3 == 0 else "No"
    return {
        "customer_id": customer_id,
        "area": "Madurai City",
        "area_type": "Urban" if index % 2 else "Rural",
        "plan": ["Basic", "Plus", "Pro"][index % 3],
        "monthly_fee": ["Rs 499", "Rs 699", "Rs 999"][index % 3],
        "tenure_months": str(index % 60 + 1),
        "avg_speed_mbps": "" if index % 8 == 0 else str(20 + index),
        "outages_last_3m": str(index % 4),
        "support_calls_last_3m": str(index % 5),
        "late_payments_last_6m": str(index % 3),
        "payment_mode": ["UPI", "Cash", "AutoPay"][index % 3],
        "final_bill_raised": "Yes" if churned == "Yes" else "No",
        "churned": churned,
    }


def test_feature_constants_exclude_prohibited_columns():
    assert train.NUMERIC == [
        "tenure_months",
        "monthly_fee",
        "avg_speed_mbps",
        "outages_last_3m",
        "support_calls_last_3m",
        "late_payments_last_6m",
    ]
    assert train.CATEGORICAL == ["plan", "payment_mode"]
    assert train.FEATURES == train.NUMERIC + train.CATEGORICAL
    assert train.TARGET == "churned"
    assert not {
        "customer_id",
        "area",
        "area_type",
        "final_bill_raised",
    } & set(train.FEATURES)


def test_split_data_is_stratified_reproducible_and_index_aligned():
    customers = prep.clean_customers(prep.load_raw("data/customers.csv"))

    X_train, X_test, y_train, y_test = train.split_data(customers)
    repeat = train.split_data(customers)

    assert (len(X_train), len(X_test), int(y_test.sum())) == (450, 150, 40)
    assert X_train.index.equals(y_train.index)
    assert X_test.index.equals(y_test.index)
    for actual, expected in zip((X_train, X_test, y_train, y_test), repeat):
        if isinstance(actual, pd.DataFrame):
            assert_frame_equal(actual, expected)
        else:
            assert_series_equal(actual, expected)


def test_build_pipeline_structure_and_training_only_imputation():
    features = pd.DataFrame(
        {"value": [1.0, None, 3.0], "kind": ["old", "known", "old"]}
    )
    labels = pd.Series([0, 1, 0])
    pipeline = train.build_pipeline(
        DummyClassifier(strategy="most_frequent"),
        numeric=["value"],
        categorical=["kind"],
    )

    assert isinstance(pipeline, Pipeline)
    assert list(pipeline.named_steps) == ["preprocessor", "model"]
    preprocessor = pipeline.named_steps["preprocessor"]
    assert isinstance(preprocessor.transformers[0][1], Pipeline)
    numeric_pipeline = preprocessor.transformers[0][1]
    assert isinstance(numeric_pipeline.named_steps["imputer"], SimpleImputer)
    assert numeric_pipeline.named_steps["imputer"].strategy == "median"
    assert isinstance(numeric_pipeline.named_steps["scaler"], StandardScaler)
    encoder = preprocessor.transformers[1][1]
    assert isinstance(encoder, OneHotEncoder)
    assert encoder.handle_unknown == "ignore"

    pipeline.fit(features, labels)
    fitted_imputer = (
        pipeline.named_steps["preprocessor"]
        .named_transformers_["numeric"]
        .named_steps["imputer"]
    )
    assert fitted_imputer.statistics_[0] == 2.0
    transformed = pipeline.named_steps["preprocessor"].transform(
        pd.DataFrame({"value": [None], "kind": ["unseen"]})
    )
    assert transformed.shape == (1, 3)


def test_evaluate_returns_metrics_and_confusion_matrix():
    actual = [1, 0, 0, 1]
    predicted = [1, 1, 0, 0]
    features = pd.DataFrame({"feature": range(4)})

    result = train.evaluate(_FixedPredictions(predicted), features, actual)

    assert result == {
        "accuracy": 0.5,
        "precision": 0.5,
        "recall": 0.5,
        "f1": 0.5,
        "confusion": [[1, 1], [1, 1]],
    }


def test_evaluate_zero_division_is_zero():
    result = train.evaluate(
        _FixedPredictions([0, 0]),
        pd.DataFrame({"feature": [1, 2]}),
        [0, 1],
    )

    assert result["precision"] == 0.0
    assert result["recall"] == 0.0
    assert result["f1"] == 0.0
    assert result["confusion"] == [[1, 0], [1, 0]]


def test_group_report_matches_example_and_handles_no_actual_churn():
    report = train.group_report(
        [1, 0, 0, 1, 1],
        [1, 1, 0, 0, 1],
        ["B", "A", "A", "B", "B"],
    )

    assert list(report.index) == ["A", "B"]
    assert report.to_dict(orient="index") == {
        "A": {
            "customers": 2,
            "actual_churn_pct": 0.0,
            "predicted_churn_pct": 50.0,
            "recall": 0.0,
        },
        "B": {
            "customers": 3,
            "actual_churn_pct": 100.0,
            "predicted_churn_pct": 66.7,
            "recall": 0.667,
        },
    }
    no_churners = train.group_report([0, 0], [1, 0], ["Rural", "Rural"])
    assert no_churners.loc["Rural", "recall"] == 0.0


def test_group_report_rejects_misaligned_lengths():
    with pytest.raises(ValueError, match="equal lengths"):
        train.group_report([1, 0], [1], ["Urban", "Rural"])


def test_main_writes_all_five_metrics_and_prints_results(tmp_path, capsys):
    dataset = tmp_path / "customers.csv"
    rows = [_raw_customer_row(f"C{index:03d}", index) for index in range(60)]
    pd.DataFrame(rows).to_csv(dataset, index=False)
    output_dir = tmp_path / "out"

    assert train.main(["--data", str(dataset), "--output-dir", str(output_dir)]) == 0

    printed = capsys.readouterr().out
    for model_name in (
        "baseline",
        "logistic",
        "logistic_balanced",
        "tree",
        "leakage_experiment_final_bill_raised",
    ):
        assert f"{model_name}:" in printed
    assert "5-fold training CV F1:" in printed
    assert "Fairness by area_type" in printed

    metrics_path = output_dir / "metrics.json"
    assert metrics_path.is_file()
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert set(metrics) == {
        "baseline",
        "logistic",
        "logistic_balanced",
        "tree",
        "leakage_experiment_final_bill_raised",
    }
    assert all(
        set(result) == {"accuracy", "precision", "recall", "f1", "confusion"}
        for result in metrics.values()
    )
