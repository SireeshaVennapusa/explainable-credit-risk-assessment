import os
import joblib
import shap
import pandas as pd

from pathlib import Path
from xgboost import XGBClassifier


# Model directory
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "credit_risk_model"


# Load trained model
model = XGBClassifier()
model.load_model(str(MODEL_DIR / "xgboost_model.json"))

# SHAP explainer
explainer = shap.TreeExplainer(model)


# Load preprocessing objects
num_imputer = joblib.load(MODEL_DIR / "num_imputer.pkl")
cat_imputer = joblib.load(MODEL_DIR / "cat_imputer.pkl")

# Compatibility fix for saved SimpleImputer objects
num_imputer._fill_dtype = num_imputer.statistics_.dtype
cat_imputer._fill_dtype = cat_imputer.statistics_.dtype

encoder = joblib.load(MODEL_DIR / "encoder.pkl")
scaler = joblib.load(MODEL_DIR / "scaler.pkl")

feature_names = joblib.load(MODEL_DIR / "feature_names.pkl")
threshold = joblib.load(MODEL_DIR / "threshold.pkl")

numerical_cols = joblib.load(MODEL_DIR / "numerical_cols.pkl")
categorical_cols = joblib.load(MODEL_DIR / "categorical_cols.pkl")


def preprocess_input(input_data):

    input_df = pd.DataFrame([input_data])

    input_df = input_df.reindex(
        columns=list(numerical_cols) + list(categorical_cols)
    )

    numerical_data = input_df[numerical_cols].copy()
    categorical_data = input_df[categorical_cols].copy()

    numerical_data = pd.DataFrame(
        num_imputer.transform(numerical_data),
        columns=numerical_cols
    )

    categorical_data = pd.DataFrame(
        cat_imputer.transform(categorical_data),
        columns=categorical_cols
    )

    numerical_data = scaler.transform(numerical_data)
    categorical_data = encoder.transform(categorical_data)

    processed_data = pd.DataFrame(
        numerical_data,
        columns=numerical_cols
    )

    encoded_columns = encoder.get_feature_names_out(categorical_cols)

    encoded_df = pd.DataFrame(
        categorical_data,
        columns=encoded_columns
    )

    processed_data = pd.concat(
        [processed_data, encoded_df],
        axis=1
    )

    processed_data = processed_data.drop(
        columns=["SK_ID_CURR"]
    )

    processed_data = processed_data[feature_names]

    return processed_data


def predict_applicant(input_data):

    processed_data = preprocess_input(input_data)

    # SHAP explanation
    shap_values = explainer(processed_data)

    feature_importance = pd.DataFrame({
        "feature": processed_data.columns,
        "shap_value": shap_values.values[0]
    })

    feature_importance["impact"] = feature_importance[
        "shap_value"
    ].apply(
        lambda x: (
            "Increases default risk"
            if x > 0
            else "Decreases default risk"
        )
    )

    top_features = feature_importance.reindex(
        feature_importance["shap_value"]
        .abs()
        .sort_values(ascending=False)
        .index
    ).head(5)

    explanations = top_features.to_dict(
        orient="records"
    )

    # Prediction
    probability = model.predict_proba(processed_data)[0, 1]

    prediction = int(probability >= threshold)

    return {
        "default_probability": round(float(probability), 4),
        "prediction": prediction,
        "risk_category": (
            "High Risk of Default"
            if prediction == 1
            else "Lower Risk of Default"
        ),
        "top_features": explanations
    }