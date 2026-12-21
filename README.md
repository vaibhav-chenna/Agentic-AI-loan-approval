# Loan Decision Intelligence

An educational Streamlit dashboard for exploring tabular data, comparing transparent rule-based checks with an MLP classifier, and reviewing illustrative model outputs.

> **Important:** This is not a credit-scoring product and must not be used to approve, deny, rank, or determine eligibility for a real person. The app is designed for synthetic data and educational analysis only. A qualified human must make any consequential decision.

## Features

- Upload a CSV and select its target label.
- Download and explore a reproducible synthetic sample dataset.
- Preprocess numeric and categorical features and train an MLP classifier.
- Review holdout metrics, a confusion matrix, feature permutation importance, and label distributions.
- Compare results with explicit demo thresholds that only identify records for further human review.
- Visualize the analysis flow using NetworkX and Matplotlib.
- Optionally ask a CrewAI explanation agent to describe one illustrative result through Gemini or Ollama.
- Exclude common identifiers and sensitive attributes from the preview and model features by default.

## Run locally

Python 3.10 or later is recommended.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

The dashboard works without an LLM provider. To enable Gemini, set `GEMINI_API_KEY` in your environment. To use Ollama, install Ollama, start its local service, and pull the model named by `OLLAMA_MODEL` (defaults to `llama3.2`). Optional provider configuration is shown in `.env.example`; do not commit real keys.

## Run tests

```powershell
python -m pytest
```

## Data handling

Uploaded data is processed by the local Streamlit process and is not saved by this application. The optional explanation feature sends the selected row's visible feature values and model outputs to the configured LLM provider. Never send personal, confidential, or unauthorized data to an external provider.

The sample data is generated locally and contains no real people or accounts. Model probabilities and metrics are illustrative and are not calibrated for real-world lending.
