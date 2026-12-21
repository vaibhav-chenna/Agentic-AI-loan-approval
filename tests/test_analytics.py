import pandas as pd
import pytest

from loan_app.analytics import excluded_by_default, make_demo_data, rule_assessment, train_and_evaluate


def test_demo_data_is_reproducible_and_has_both_classes():
    first = make_demo_data(rows=120)
    second = make_demo_data(rows=120)

    pd.testing.assert_frame_equal(first, second)
    assert set(first["synthetic_status"]) == {"Eligible", "Review"}


def test_rule_assessment_never_outputs_approval_decisions():
    result = rule_assessment(
        pd.DataFrame(
            {
                "credit_score": [720, 600],
                "annual_income": [80_000, 25_000],
                "debt_to_income": [0.2, 0.6],
            }
        )
    )

    assert result["rule_review_band"].tolist() == [
        "Meets more demo thresholds",
        "Needs human review",
    ]
    assert not result["rule_review_band"].str.contains("approv|deni", case=False).any()


def test_excluded_by_default_detects_identifiers_and_sensitive_attributes():
    assert excluded_by_default("customer_id")
    assert excluded_by_default("Gender")
    assert not excluded_by_default("credit_score")


def test_train_and_evaluate_returns_holdout_results():
    data = make_demo_data(rows=120)
    result = train_and_evaluate(data, "synthetic_status")

    assert result.metrics["test_rows"] == 30
    assert set(result.predictions["mlp_class_prediction"]).issubset({"Eligible", "Review"})
    assert result.confusion.values.sum() == 30


def test_train_and_evaluate_always_excludes_sensitive_features():
    data = make_demo_data(rows=120)
    data["gender"] = ["F", "M"] * 60
    result = train_and_evaluate(data, "synthetic_status")

    assert "gender" not in result.feature_importance["feature"].tolist()


def test_train_and_evaluate_rejects_sensitive_target():
    data = make_demo_data(rows=120)
    data["gender"] = ["F", "M"] * 60

    with pytest.raises(ValueError, match="cannot be used as the target"):
        train_and_evaluate(data, "gender")


def test_train_and_evaluate_rejects_too_small_dataset():
    with pytest.raises(ValueError, match="At least 20 rows"):
        train_and_evaluate(make_demo_data(rows=12), "synthetic_status")
