# Explainable AI-Based Credit Risk Assessment and Loan Default Prediction System

## Project Overview
An end-to-end Machine Learning application that predicts the likelihood of loan default using an XGBoost classifier. The application provides model explanations using SHAP and allows users to obtain predictions through an interactive Streamlit interface.

## Key Features
- Credit default prediction using a tuned XGBoost model.
- Data preprocessing with numerical and categorical imputation, encoding, and scaling.
- Class imbalance handling and classification threshold tuning.
- Model evaluation using Precision, Recall, F1-score, ROC-AUC, and PR-AUC.
- Explainable AI using SHAP to identify the top five features influencing predictions.
- FastAPI backend for prediction requests.
- Streamlit frontend for interactive applicant input and results.

## Model Performance

| Metric | Result |
|---|---:|
| ROC-AUC | 0.7599 |
| PR-AUC | 0.2517 |
| Accuracy | 87% |
| Default-class Precision | 27% |
| Default-class Recall | 35% |
| Classification Threshold | 0.70 |

*Results are from the held-out test set. Performance should be interpreted in the context of the dataset's class imbalance.*

## Technology Stack
- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- SHAP
- FastAPI
- Streamlit

## Project Structure

```text
credit_risk_assessment/
├── credit_risk_model/
│   ├── xgboost_model.json
│   ├── num_imputer.pkl
│   ├── cat_imputer.pkl
│   ├── encoder.pkl
│   ├── scaler.pkl
│   ├── threshold.pkl
│   ├── numerical_cols.pkl
│   ├── categorical_cols.pkl
│   └── feature_names.pkl
├── api.py
├── app.py
├── predict.py
├── requirements.txt
├── test_api.py
├── feature_details.txt
├── .gitignore
└── README.md
```

## Installation

### Prerequisites
- Python 3.12
- Git

### 1. Clone the repository

```bash
git clone https://github.com/SireeshaVennapusa/explainable-credit-risk-assessment.git
cd explainable-credit-risk-assessment

2. Create and activate a virtual environment.
python -m venv .venv
.\.venv\Scripts\Activate.ps1
source .venv/bin/activate

3. Install dependencies:

python -m pip install --upgrade pip
pip install -r requirements.txt



## Run the Application

Start the FastAPI backend:

```bash
python -m uvicorn api:app --reload
```

Open the API documentation:

```text
http://127.0.0.1:8000/docs
```

In a second terminal, start Streamlit:

```bash
python -m streamlit run app.py
```

Open:

```text
http://localhost:8501
```

## Explainable AI

SHAP (SHapley Additive exPlanations) is used to explain individual model predictions by identifying the features that contribute most strongly to the model's output.

## Dataset

The project uses the Home Credit Default Risk dataset from Kaggle.

## Limitations

- The Streamlit interface collects only a subset of the features used during model training. Other features are imputed using the saved training preprocessing objects.
- Predictions are intended for educational and demonstration purposes.
- Model explanations describe learned associations, not causal relationships.
- This prototype is not intended for real-world lending decisions.

## Author

Vennapusa Sireesha
M.Tech Data Science Student | Delhi Technological University
- GitHub: https://github.com/SireeshaVennapusa
- LinkedIn: https://www.linkedin.com/in/v-sireesha-521b9a240

## Application Screenshots

### Streamlit Web Application
![Streamlit Application](screenshots/streamlit_app.jpeg)

### FastAPI Swagger Documentation
![FastAPI Prediction](screenshots/api_prediction.png)
