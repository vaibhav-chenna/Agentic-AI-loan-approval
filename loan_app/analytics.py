from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass
class AnalysisResult:
    predictions: pd.DataFrame
    metrics: dict[str, object]
    confusion: pd.DataFrame
    feature_importance: pd.DataFrame


SENSITIVE_HINTS = (
    "age",
    "gender",
    "sex",
    "race",
    "ethnicity",
    "religion",
    "disability",
    "marital",
    "nationality",
    "postal",
    "zip",
)

IDENTIFIER_HINTS = (
    "name",
    "email",
    "phone",
    "ssn",
    "account",
    "customer_id",
    "loan_id",
)


def excluded_by_default(column: str) -> bool:
    normalized = column.strip().lower().replace(" ", "_")
    return any(hint in normalized for hint in SENSITIVE_HINTS + IDENTIFIER_HINTS)


def make_demo_data(rows: int = 240, random_state: int = 17) -> pd.DataFrame:
    """Create reproducible, entirely synthetic records for exploring the dashboard."""
    rng = np.random.default_rng(random_state)
    credit_score = rng.integers(520, 851, size=rows)
    annual_income = rng.integers(24_000, 151_000, size=rows)
    debt_to_income = np.round(rng.uniform(0.08, 0.68, size=rows), 3)
    employment_years = rng.integers(0, 26, size=rows)
    loan_amount = rng.integers(3_000, 61_000, size=rows)

    score = (
        (credit_score >= 680).astype(int)
        + (annual_income >= 45_000).astype(int)
        + (debt_to_income <= 0.40).astype(int)
        + (employment_years >= 2).astype(int)
        + (loan_amount / annual_income <= 0.35).astype(int)
    )
    labels = np.where(score + rng.integers(-1, 2, size=rows) >= 3, "Eligible", "Review")

    return pd.DataFrame(
        {
            "credit_score": credit_score,
            "annual_income": annual_income,
            "debt_to_income": debt_to_income,
            "employment_years": employment_years,
            "loan_amount": loan_amount,
            "synthetic_status": labels,
        }
    )


def _numeric_column(data: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    normalized = {column.strip().lower().replace(" ", "_"): column for column in data.columns}
    for candidate in candidates:
        if candidate in normalized:
            column = normalized[candidate]
            if pd.to_numeric(data[column], errors="coerce").notna().any():
                return column
    return None


def rule_assessment(data: pd.DataFrame) -> pd.DataFrame:
    """Apply transparent demo thresholds; never label a record approved or declined."""
    checks: list[tuple[str, tuple[str, ...], object]] = [
        ("credit_score", ("credit_score", "creditscore"), lambda value: value >= 680),
        ("annual_income", ("annual_income", "income"), lambda value: value >= 40_000),
        ("debt_to_income", ("debt_to_income", "dti"), lambda value: value <= 0.40),
        ("employment_years", ("employment_years", "years_employed"), lambda value: value >= 1),
    ]
    available = [
        (name, _numeric_column(data, aliases), predicate)
        for name, aliases, predicate in checks
    ]
    available = [(name, column, predicate) for name, column, predicate in available if column]

    if not available:
        return pd.DataFrame(
            {
                "rule_score": np.nan,
                "rule_review_band": "No supported numeric fields",
            },
            index=data.index,
        )

    outcomes = pd.DataFrame(index=data.index)
    for name, column, predicate in available:
        values = pd.to_numeric(data[column], errors="coerce")
        outcomes[name] = predicate(values).where(values.notna())

    score = outcomes.mean(axis=1)
    return pd.DataFrame(
        {
            "rule_score": score,
            "rule_review_band": np.where(
                score >= 0.75,
                "Meets more demo thresholds",
                "Needs human review",
            ),
        },
        index=data.index,
    )


def train_and_evaluate(
    data: pd.DataFrame,
    target_column: str,
    excluded_features: list[str] | None = None,
) -> AnalysisResult:
    if target_column not in data.columns:
        raise ValueError("Choose a target column that exists in the uploaded dataset.")
    if excluded_by_default(target_column):
        raise ValueError("Sensitive attributes and identifiers cannot be used as the target column.")

    excluded = set(excluded_features or []) | {target_column}
    excluded.update(column for column in data.columns if excluded_by_default(column))
    feature_columns = [column for column in data.columns if column not in excluded]
    if not feature_columns:
        raise ValueError("Keep at least one feature column in addition to the target.")

    valid_target = data[target_column].notna()
    working = data.loc[valid_target, feature_columns].copy()
    target = data.loc[valid_target, target_column].astype(str).str.strip()
    nonempty = target.ne("")
    working = working.loc[nonempty]
    target = target.loc[nonempty]

    if len(working) < 20:
        raise ValueError("At least 20 rows with a non-empty target are needed for a holdout evaluation.")
    if target.nunique() < 2:
        raise ValueError("The target column must contain at least two classes.")
    if target.value_counts().min() < 2:
        raise ValueError("Each target class needs at least two rows for a stratified holdout split.")

    numeric_columns = working.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_columns = [column for column in working.columns if column not in numeric_columns]
    transformers = []

    if numeric_columns:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_columns,
            )
        )
    if categorical_columns:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_columns,
            )
        )

    preprocessing = ColumnTransformer(transformers=transformers)
    model = Pipeline(
        [
            ("preprocessing", preprocessing),
            (
                "classifier",
                MLPClassifier(
                    hidden_layer_sizes=(48, 24),
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )

    x_train, x_test, y_train, y_test = train_test_split(
        working,
        target,
        test_size=0.25,
        random_state=42,
        stratify=target,
    )
    model.fit(x_train, y_train)
    test_predictions = model.predict(x_test)
    all_predictions = model.predict(working)
    all_probabilities = model.predict_proba(working)
    classes = model.named_steps["classifier"].classes_

    predictions = pd.DataFrame(
        {
            "mlp_class_prediction": all_predictions,
            "mlp_prediction_confidence": all_probabilities.max(axis=1),
        },
        index=working.index,
    )
    for class_index, class_name in enumerate(classes):
        predictions[f"mlp_probability_{class_name}"] = all_probabilities[:, class_index]

    labels = list(classes)
    report = classification_report(
        y_test,
        test_predictions,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_test, test_predictions, labels=labels)
    confusion = pd.DataFrame(matrix, index=labels, columns=labels)

    importance = permutation_importance(
        model,
        x_test,
        y_test,
        scoring="accuracy",
        n_repeats=5,
        random_state=42,
    )
    feature_importance = (
        pd.DataFrame(
            {
                "feature": feature_columns,
                "importance": importance.importances_mean,
                "std": importance.importances_std,
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    return AnalysisResult(
        predictions=predictions,
        metrics={
            "accuracy": accuracy_score(y_test, test_predictions),
            "report": report,
            "test_rows": len(y_test),
            "train_rows": len(y_train),
        },
        confusion=confusion,
        feature_importance=feature_importance,
    )
