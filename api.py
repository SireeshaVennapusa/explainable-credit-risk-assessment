
from fastapi import FastAPI, HTTPException
from typing import Any

from predict import predict_applicant

app = FastAPI(
    title="Credit Risk Assessment API",
    description="API for predicting loan default risk using XGBoost",
    version="1.0"
)


@app.get("/")
def home():
    return {
        "message": "Credit Risk Assessment API is running!"
    }


@app.post("/predict")
def predict(data: dict[str, Any]):
    try:
        result = predict_applicant(data)
        return result

    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )
