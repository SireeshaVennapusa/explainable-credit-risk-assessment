
import pandas as pd
import requests

# Load the sample applicant
df = pd.read_csv("sample_applicant.csv")

# Convert applicant data into JSON-compatible values
payload = (
    df.astype(object)
      .where(pd.notna(df), None)
      .iloc[0]
      .to_dict()
)

# Send applicant data to FastAPI
response = requests.post(
    "http://127.0.0.1:8000/predict",
    json=payload
)

print("Status Code:", response.status_code)
print("API Response:", response.json())
