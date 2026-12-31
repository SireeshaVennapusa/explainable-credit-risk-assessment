# Explainable AI-Based Credit Risk Assessment and Loan Default Prediction System

## Project Overview
An end-to-end Machine Learning application that predicts the likelihood of loan default using an XGBoost classifier. The application provides model explanations using SHAP and allows users to obtain predictions through an interactive Streamlit interface.


## Live Demo

- **Streamlit Web Application:** [Try the Credit Risk Assessment App](https://explainable-credit-risk-assessment-edmbr6dzn7zjwcjsyu9ryx.streamlit.app/)
- **FastAPI Backend:** https://credit-risk-api-lksw.onrender.com
- **API Documentation:** https://credit-risk-api-lksw.onrender.com/docs

The application uses a Streamlit frontend connected to a FastAPI backend. Users can enter applicant details, receive a loan default risk prediction, and view SHAP-based explanations for the prediction.

Note: The application is an educational prototype and is not intended for real-world lending decisions.

## Key Features
- Credit default prediction using a tuned XGBoost model.
- Data preprocessing with numerical and categorical imputation, encoding, and scaling.
- Class imbalance handling and classification threshold tuning.
- Model evaluation using Precision, Recall, F1-score, ROC-AUC, and PR-AUC.
- Explainable AI using SHAP to identify the top five features influencing predictions.
- FastAPI backend for prediction requests.
- Streamlit frontend for interactive applicant input and results.

## Model Performance

The tuned XGBoost model was evaluated on a held-out test set using a classification threshold of 0.70.

| Metric | Result |
|---|---:|
| ROC-AUC | 0.7599 |
| PR-AUC | 0.2517 |
| Accuracy | 87% |
| Default-class Precision | 27% |
| Default-class Recall | 35% |
| Default-class F1-score | 31% |
| Classification Threshold | 0.70 |

### Confusion Matrix

| | Predicted Non-Default | Predicted Default |
|---|---:|---:|
| Actual Non-Default | 51,894 | 4,644 |
| Actual Default | 3,212 | 1,753 |

### Performance Interpretation

- The model correctly identifies 1,753 actual defaults out of 4,965.
- Default-class recall of approximately 35% indicates that the model identifies about one-third of actual defaults.
- The 27% precision indicates that some predicted defaults are actually non-defaults.
- PR-AUC is included because the dataset has an imbalanced target distribution.

The classification threshold was tuned to balance precision and recall for the default class. The selected threshold of 0.70 is used by the deployed application.

*These results represent model performance on the held-out test set. The system is an educational prototype and is not intended for real-world lending decisions.*

## Technology Stack
- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- SHAP
- FastAPI
- Streamlit
- Python 3.12
- Git

## Tested Environment

The project was tested using:

- Python 3.12.10
- Pandas 2.2.3
- NumPy 2.5.5
- Scikit-learn 1.6.1
- XGBoost 3.4.1
- SHAP 0.54.1
- Joblib 1.6.0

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
├── screenshots/
│   ├── api_prediction.png
│   └── streamlit_app.jpeg
├── api.py
├── app.py
├── predict.py
├── test_api.py
├── requirements.txt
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
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux/macOS:**

```bash
source .venv/bin/activate
```

### 4. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the Application

### 1. Start the FastAPI backend

```bash
python -m uvicorn api:app --reload
```

Open the API documentation:

http://127.0.0.1:8000/docs

### 2. Start the Streamlit frontend

Open a second terminal, activate the virtual environment, and run:

```bash
python -m streamlit run app.py
```

Open the application:

http://localhost:8501

### 3. Run API Test

Make sure the FastAPI backend is running in another terminal.

Execute:

```bash
python test_api.py
```

Expected output:

```text
Status Code: 200
API test passed successfully!
```

This test sends sample applicant data to the prediction API and verifies the response.

## Explainable AI (SHAP)

SHAP (SHapley Additive exPlanations) is used to interpret predictions made by the trained XGBoost model.

The application identifies the top five features influencing each individual prediction and displays their SHAP values.

- **Positive SHAP value:** Pushes the model output towards a higher predicted default risk.
- **Negative SHAP value:** Pushes the model output towards a lower predicted default risk.
- **Feature importance:** Helps identify which input features have the strongest influence on an individual prediction.

SHAP explanations describe how features contribute to model predictions. They do not establish causal relationships.

## Dataset

This project uses the [Home Credit Default Risk dataset](https://www.kaggle.com/competitions/home-credit-default-risk/data) from Kaggle.

The dataset contains applicant information, financial attributes, and loan repayment behavior. The target variable `TARGET` indicates whether an applicant experienced loan repayment difficulty.

- `TARGET = 0`: No recorded repayment difficulty.
- `TARGET = 1`: Repayment difficulty recorded.

The dataset is used for educational and machine learning experimentation purposes.

## Limitations

- The Streamlit interface collects only a subset of the features used during model training. Other features are imputed using the saved training preprocessing objects.
- Predictions are intended for educational and demonstration purposes.
- Model explanations describe learned associations, not causal relationships.
- This prototype is not intended for real-world lending decisions.

## Author

**Vennapusa Sireesha**  
M.Tech Data Science Student  
Delhi Technological University

- GitHub: [SireeshaVennapusa](https://github.com/SireeshaVennapusa)
- LinkedIn: [V. Sireesha](https://www.linkedin.com/in/v-sireesha-521b9a240)

## Application Screenshots

### Streamlit Web Application

![Streamlit Application](screenshots/streamlit_app.jpeg)

### FastAPI Swagger Documentation

![FastAPI Prediction](screenshots/api_prediction.png)
