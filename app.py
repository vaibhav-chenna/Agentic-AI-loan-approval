from __future__ import annotations

import hashlib
import io
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from loan_app.analytics import (
    excluded_by_default,
    make_demo_data,
    rule_assessment,
    train_and_evaluate,
)
from loan_app.explanations import explain_with_crew


st.set_page_config(
    page_title="Loan Decision Intelligence",
    page_icon="📊",
    layout="wide",
)


def load_data(uploaded_file: st.runtime.uploaded_file_manager.UploadedFile | None) -> tuple[pd.DataFrame, str]:
    if uploaded_file is None:
        return make_demo_data(), "Synthetic demo data"
    if uploaded_file.size > 25 * 1024 * 1024:
        raise ValueError("CSV uploads must be 25 MB or smaller.")
    try:
        data = pd.read_csv(io.BytesIO(uploaded_file.getvalue()))
    except (UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ValueError(f"Could not read the uploaded file as a CSV: {exc}") from exc
    if data.empty:
        raise ValueError("The selected CSV has no rows.")
    if len(data.columns) < 2:
        raise ValueError("The CSV must include a target column and at least one feature column.")
    return data, uploaded_file.name


def render_network() -> None:
    graph = nx.DiGraph()
    nodes = [
        ("CSV Data", "source"),
        ("Validation", "process"),
        ("Rules", "model"),
        ("MLP", "model"),
        ("Evaluation", "process"),
        ("Human Review", "output"),
    ]
    graph.add_nodes_from((name, {"role": role}) for name, role in nodes)
    graph.add_edges_from(
        [
            ("CSV Data", "Validation"),
            ("Validation", "Rules"),
            ("Validation", "MLP"),
            ("Rules", "Evaluation"),
            ("MLP", "Evaluation"),
            ("Evaluation", "Human Review"),
        ]
    )
    positions = {
        "CSV Data": (0, 1),
        "Validation": (1.3, 1),
        "Rules": (2.7, 1.65),
        "MLP": (2.7, 0.35),
        "Evaluation": (4.1, 1),
        "Human Review": (5.5, 1),
    }
    colors = {
        "source": "#4f46e5",
        "process": "#0ea5e9",
        "model": "#8b5cf6",
        "output": "#059669",
    }
    node_colors = [colors[graph.nodes[node]["role"]] for node in graph.nodes]

    figure, axis = plt.subplots(figsize=(11, 3.2))
    nx.draw_networkx(
        graph,
        pos=positions,
        ax=axis,
        node_color=node_colors,
        node_size=3000,
        font_color="white",
        font_size=9,
        font_weight="bold",
        arrows=True,
        arrowsize=18,
        edge_color="#94a3b8",
        width=1.6,
    )
    axis.set_axis_off()
    figure.tight_layout()
    st.pyplot(figure, use_container_width=True)
    plt.close(figure)


st.title("Loan Decision Intelligence")
st.caption("An educational decision-support sandbox for exploring tabular data and model behavior.")
st.warning(
    "This prototype is not a credit-scoring product. Never use its output to approve, deny, "
    "rank, or determine eligibility for a real person. Use synthetic or properly authorized, "
    "de-identified data; a qualified human must make any consequential decision."
)

with st.sidebar:
    st.header("Dataset")
    uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])

try:
    data, dataset_name = load_data(uploaded_file)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

if uploaded_file is None:
    sample = make_demo_data().to_csv(index=False).encode("utf-8")
    st.sidebar.download_button(
        "Download synthetic sample CSV",
        data=sample,
        file_name="synthetic_loan_demo.csv",
        mime="text/csv",
    )

dataset_digest = hashlib.sha256(data.to_csv(index=False).encode("utf-8")).hexdigest()

with st.sidebar:
    st.header("Analysis setup")
    target_options = [column for column in data.columns if not excluded_by_default(column)]
    if not target_options:
        st.error("No supported target columns remain after excluding sensitive fields and identifiers.")
        st.stop()
    default_target_index = (
        target_options.index("synthetic_status")
        if "synthetic_status" in data.columns
        else len(target_options) - 1
    )
    target_column = st.selectbox(
        "Target / label column",
        options=target_options,
        index=default_target_index,
        help="Choose the existing outcome label to evaluate. The app does not decide real loan outcomes.",
    )
    excluded_features = st.multiselect(
        "Exclude columns from model features",
        options=[
            column
            for column in data.columns
            if column != target_column and not excluded_by_default(column)
        ],
    )
    run_analysis = st.button("Train and analyze", type="primary", use_container_width=True)

st.subheader(f"Dataset: {dataset_name}")
st.write(f"{len(data):,} rows · {len(data.columns):,} columns")
hidden_columns = [
    column
    for column in data.columns
    if excluded_by_default(column) or column in excluded_features
]
preview_columns = [column for column in data.columns if column not in set(hidden_columns)]
st.caption(
    "Potential identifiers and sensitive attributes are hidden from the preview and always "
    "excluded from model features. Review your dataset permissions before upload."
)
st.dataframe(data.loc[:, preview_columns].head(8), use_container_width=True)

if run_analysis:
    with st.spinner("Training the MLP and evaluating a held-out sample..."):
        try:
            result = train_and_evaluate(data, target_column, excluded_features)
            rules = rule_assessment(data)
            predictions = result.predictions.join(rules).join(data[target_column].rename("actual_label"))
            st.session_state["analysis"] = {
                "dataset_digest": dataset_digest,
                "target_column": target_column,
                "result": result,
                "predictions": predictions,
            }
        except (ValueError, TypeError) as exc:
            st.error(str(exc))
            st.stop()

analysis = st.session_state.get("analysis")
if (
    not analysis
    or analysis["dataset_digest"] != dataset_digest
    or analysis["target_column"] != target_column
):
    st.info("Choose the label column and select **Train and analyze** to begin.")
    st.stop()

result = analysis["result"]
predictions = analysis["predictions"]
metric_columns = st.columns(3)
metric_columns[0].metric("Holdout accuracy", f"{result.metrics['accuracy']:.1%}")
metric_columns[1].metric("Training rows", f"{result.metrics['train_rows']:,}")
metric_columns[2].metric("Holdout rows", f"{result.metrics['test_rows']:,}")

performance_tab, data_tab, explain_tab = st.tabs(
    ["Model performance", "Data exploration", "Agent explanation"]
)

with performance_tab:
    left, right = st.columns(2)
    with left:
        st.markdown("#### Holdout classification report")
        report = pd.DataFrame(result.metrics["report"]).transpose()
        st.dataframe(report.round(3), use_container_width=True)
    with right:
        st.markdown("#### Holdout confusion matrix")
        figure = go.Figure(
            data=go.Heatmap(
                z=result.confusion.values,
                x=[str(value) for value in result.confusion.columns],
                y=[str(value) for value in result.confusion.index],
                colorscale="Blues",
                text=result.confusion.values,
                texttemplate="%{text}",
            )
        )
        figure.update_layout(
            xaxis_title="Predicted label",
            yaxis_title="Actual label",
            margin=dict(l=20, r=20, t=15, b=20),
        )
        st.plotly_chart(figure, use_container_width=True)

    st.markdown("#### Feature permutation importance")
    importance = result.feature_importance
    importance_figure = px.bar(
        importance.sort_values("importance"),
        x="importance",
        y="feature",
        error_x="std",
        orientation="h",
        labels={"importance": "Change in holdout accuracy", "feature": "Input feature"},
    )
    st.plotly_chart(importance_figure, use_container_width=True)
    st.caption("Permutation importance is descriptive, not causal or a fairness assessment.")

    st.markdown("#### Decision workflow")
    render_network()
    st.caption("The final stage is human review; this prototype does not automate a lending decision.")

with data_tab:
    st.markdown("#### Label distribution")
    label_counts = data[target_column].fillna("Missing").astype(str).value_counts().rename_axis("label").reset_index(name="rows")
    st.plotly_chart(
        px.bar(label_counts, x="label", y="rows", color="label"),
        use_container_width=True,
    )
    numeric_data = data.select_dtypes(include="number")
    if numeric_data.shape[1] >= 2:
        st.markdown("#### Numeric feature relationships")
        st.plotly_chart(
            px.scatter_matrix(numeric_data, dimensions=list(numeric_data.columns[:5])),
            use_container_width=True,
        )
    st.markdown("#### Illustrative row-level outputs")
    visible_predictions = predictions.drop(
        columns=[column for column in hidden_columns if column in predictions.columns],
        errors="ignore",
    )
    st.dataframe(visible_predictions.head(100), use_container_width=True)
    csv_bytes = visible_predictions.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download illustrative analysis CSV",
        data=csv_bytes,
        file_name="illustrative_analysis.csv",
        mime="text/csv",
    )

with explain_tab:
    st.markdown("#### Explain one illustrative model output")
    st.caption(
        "CrewAI orchestrates a single explanation through your chosen provider. Only the "
        "selected row's visible columns and model outputs are sent to the provider. Do not "
        "use this feature with personal or confidential data."
    )
    row_index = st.selectbox(
        "Select a dataset row",
        options=list(predictions.index),
        format_func=lambda index: f"Row {index + 1}",
    )
    provider = st.selectbox("LLM provider", ["Gemini", "Ollama"])
    row_result = predictions.loc[row_index]
    context_columns = [
        column
        for column in data.columns
        if column not in set(hidden_columns) and column != target_column
    ]
    context = {
        "features": data.loc[row_index, context_columns].to_dict(),
        "illustrative_model_class": str(row_result["mlp_class_prediction"]),
        "illustrative_confidence": round(float(row_result["mlp_prediction_confidence"]), 3),
        "rule_review_band": str(row_result["rule_review_band"]),
        "rule_score": (
            round(float(row_result["rule_score"]), 3)
            if pd.notna(row_result["rule_score"])
            else None
        ),
    }
    if st.button("Ask CrewAI to explain", type="primary"):
        try:
            with st.spinner(f"Requesting a cautious explanation from {provider}..."):
                explanation = explain_with_crew(provider, context)
            st.markdown(explanation)
        except (RuntimeError, ValueError, OSError) as exc:
            st.error(str(exc))
    st.json(context)
