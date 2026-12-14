import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

import prep


NUMERIC = [
    "tenure_months",
    "monthly_fee",
    "avg_speed_mbps",
    "outages_last_3m",
    "support_calls_last_3m",
    "late_payments_last_6m",
]
CATEGORICAL = ["plan", "payment_mode"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "churned"


# AI-assisted (GitHub Copilot), checked by me - AI_Log Entry 4.
def split_data(df, features=FEATURES):
    """Split features and target once, preserving indexes for later analysis."""
    return train_test_split(
        df[features],
        df[TARGET],
        test_size=0.25,
        stratify=df[TARGET],
        random_state=42,
    )


# AI-assisted (GitHub Copilot), checked by me - AI_Log Entry 4.
def build_pipeline(model, numeric=NUMERIC, categorical=CATEGORICAL):
    """Build training-fitted preprocessing followed by the supplied estimator."""
    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    preprocessing = ColumnTransformer(
        [
            ("numeric", numeric_pipeline, numeric),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical,
            ),
        ]
    )
    return Pipeline([("preprocessor", preprocessing), ("model", model)])


# AI-assisted (GitHub Copilot), checked by me - AI_Log Entry 4.
def evaluate(pipe, X_test, y_test):
    """Evaluate positive-class predictions and return standard metrics."""
    predictions = pipe.predict(X_test)
    return {
        "accuracy": round(accuracy_score(y_test, predictions), 3),
        "precision": round(
            precision_score(y_test, predictions, pos_label=1, zero_division=0),
            3,
        ),
        "recall": round(
            recall_score(y_test, predictions, pos_label=1, zero_division=0), 3
        ),
        "f1": round(f1_score(y_test, predictions, pos_label=1, zero_division=0), 3),
        "confusion": confusion_matrix(y_test, predictions, labels=[0, 1]).tolist(),
    }


# AI-assisted (GitHub Copilot), checked by me - AI_Log Entry 4.
def group_report(y_true, y_pred, groups):
    """Summarize churn and recall by group, pairing input values by row order."""
    actual = list(y_true)
    predicted = list(y_pred)
    group_values = list(groups)
    if not (len(actual) == len(predicted) == len(group_values)):
        raise ValueError("y_true, y_pred, and groups must have equal lengths")

    observations = pd.DataFrame(
        {"actual": actual, "predicted": predicted, "group": group_values}
    )
    grouped = observations.groupby("group", sort=True, dropna=False)
    report = grouped.agg(
        customers=("actual", "size"),
        actual_churn_pct=("actual", lambda values: values.mean() * 100),
        predicted_churn_pct=("predicted", lambda values: values.mean() * 100),
    )
    true_positives = observations.assign(
        true_positive=(observations["actual"] == 1)
        & (observations["predicted"] == 1)
    ).groupby("group", sort=True, dropna=False)["true_positive"].sum()
    actual_positive = grouped["actual"].sum()
    report["recall"] = [
        round(true_positives.loc[group] / positives, 3) if positives else 0.0
        for group, positives in actual_positive.items()
    ]
    report["actual_churn_pct"] = report["actual_churn_pct"].round(1)
    report["predicted_churn_pct"] = report["predicted_churn_pct"].round(1)
    return report[
        ["customers", "actual_churn_pct", "predicted_churn_pct", "recall"]
    ]


# AI-assisted (GitHub Copilot), checked by me - AI_Log Entry 4.
def main(argv=None):
    """Train and compare permitted churn models and save their metrics."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/customers.csv")
    parser.add_argument("--output-dir", default="out")
    args = parser.parse_args(argv)

    customers = prep.clean_customers(prep.load_raw(args.data))
    X_train, X_test, y_train, y_test = split_data(customers)
    models = {
        "baseline": DummyClassifier(strategy="most_frequent"),
        "logistic": LogisticRegression(max_iter=1000),
        "logistic_balanced": LogisticRegression(
            max_iter=1000, class_weight="balanced"
        ),
        "tree": DecisionTreeClassifier(max_depth=4, random_state=42),
    }
    results = {}
    fitted_models = {}
    for name, model in models.items():
        pipeline = build_pipeline(model)
        pipeline.fit(X_train, y_train)
        fitted_models[name] = pipeline
        results[name] = evaluate(pipeline, X_test, y_test)
        metrics = results[name]
        print(
            f"{name}: accuracy={metrics['accuracy']:.3f}, "
            f"precision={metrics['precision']:.3f}, "
            f"recall={metrics['recall']:.3f}, f1={metrics['f1']:.3f}, "
            f"confusion={metrics['confusion']}"
        )

    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    balanced_pipeline = build_pipeline(
        LogisticRegression(max_iter=1000, class_weight="balanced")
    )
    cv_scores = cross_val_score(
        balanced_pipeline,
        X_train,
        y_train,
        cv=folds,
        scoring="f1",
    )
    cv_mean = cv_scores.mean()
    cv_std = cv_scores.std()
    print(
        "logistic_balanced 5-fold training CV F1: "
        f"mean={cv_mean:.3f}, std={cv_std:.3f}"
    )

    leakage_feature = "final_bill_raised"
    leakage_features = FEATURES + [leakage_feature]
    X_leak_train, X_leak_test, y_leak_train, y_leak_test = split_data(
        customers, features=leakage_features
    )
    leakage_pipeline = build_pipeline(
        LogisticRegression(max_iter=1000),
        categorical=CATEGORICAL + [leakage_feature],
    )
    leakage_pipeline.fit(X_leak_train, y_leak_train)
    results["leakage_experiment_final_bill_raised"] = evaluate(
        leakage_pipeline, X_leak_test, y_leak_test
    )
    metrics = results["leakage_experiment_final_bill_raised"]
    print(
        "leakage_experiment_final_bill_raised: "
        f"accuracy={metrics['accuracy']:.3f}, "
        f"precision={metrics['precision']:.3f}, "
        f"recall={metrics['recall']:.3f}, f1={metrics['f1']:.3f}, "
        f"confusion={metrics['confusion']}"
    )
    print(
        "Leakage note: final_bill_raised may be recorded after cancellation; "
        "its high score is not a valid estimate for pre-churn retention."
    )

    balanced_predictions = fitted_models["logistic_balanced"].predict(X_test)
    groups = customers.loc[X_test.index, "area_type"]
    fairness = group_report(y_test, balanced_predictions, groups)
    print("Fairness by area_type (not used as a model feature):")
    print(fairness.to_string())

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as metrics_file:
        json.dump(results, metrics_file, indent=2)
        metrics_file.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
