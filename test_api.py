

import requests

# Sample applicant data
payload = {
    "AMT_INCOME_TOTAL": 300000,
    "AMT_CREDIT": 500000,
    "AMT_ANNUITY": 25000,
    "AMT_GOODS_PRICE": 450000,
    "CNT_CHILDREN": 0,
    "CODE_GENDER": "F"
}

# Send applicant data to FastAPI
response = requests.post(
    "http://127.0.0.1:8000/predict",
    json=payload
)

print("Status Code:", response.status_code)
print("API Response:", response.json())

# Verify the API response
assert response.status_code == 200
assert "default_probability" in response.json()
assert "prediction" in response.json()

print("API test passed successfully!")
