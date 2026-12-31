import os
import streamlit as st
import requests
import pandas as pd
# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="AI Credit Risk Assessment",
    page_icon="💳",
    layout="wide"
)

try:
    API_URL = st.secrets["API_URL"]
except (KeyError, FileNotFoundError):
    API_URL = os.getenv(
        "API_URL",
        "http://127.0.0.1:8000/predict"
    )
# ---------------- HEADER ----------------

st.title("💳 AI-Based Credit Risk Assessment")
st.write(
    "An Explainable AI-powered system for estimating "
    "loan default probability using XGBoost."
)

st.divider()

st.info(
    "Enter applicant details below. Some advanced model features "
    "are not collected in this prototype and will be imputed "
    "using training-data statistics."
)

# ---------------- APPLICANT FORM ----------------

with st.form("applicant_form"):

    st.subheader("1. Personal Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input(
            "Age (years)", min_value=18,
            max_value=100, value=25
        )

        gender = st.selectbox(
            "Gender", ["F", "M"]
        )

    with col2:
        children = st.number_input(
            "Number of Children",
            min_value=0, max_value=20, value=0
        )

        family_members = st.number_input(
            "Family Members",
            min_value=1, max_value=25, value=2
        )

    with col3:
        family_status = st.selectbox(
            "Family Status",
            [
                "Single / not married",
                "Married",
                "Civil marriage",
                "Separated",
                "Widow"
            ]
        )

        education = st.selectbox(
            "Education",
            [
                "Secondary / secondary special",
                "Higher education",
                "Incomplete higher",
                "Lower secondary",
                "Academic degree"
            ]
        )

    st.divider()
    st.subheader("2. Financial Information")

    col1, col2 = st.columns(2)

    with col1:
        income = st.number_input(
            "Annual Income",
            min_value=0.0,
            value=300000.0,
            step=10000.0
        )

        credit = st.number_input(
            "Loan Amount",
            min_value=0.0,
            value=500000.0,
            step=10000.0
        )

    with col2:
        annuity = st.number_input(
            "Annual Loan Repayment (Annuity)",
            min_value=0.0,
            value=25000.0,
            step=1000.0
        )

        goods_price = st.number_input(
            "Price of Goods",
            min_value=0.0,
            value=450000.0,
            step=10000.0
        )

    st.divider()
    st.subheader("3. Employment Information")

    col1, col2 = st.columns(2)

    with col1:
        income_type = st.selectbox(
            "Income Type",
            [
                "Working",
                "Commercial associate",
                "Pensioner",
                "State servant",
                "Businessman",
                "Student",
                "Unemployed"
            ]
        )

        employment_years = st.number_input(
            "Years Employed",
            min_value=0.0,
            max_value=60.0,
            value=2.0,
            step=1.0
        )

    with col2:
        occupation = st.selectbox(
            "Occupation",
            [
                "Laborers",
                "Core staff",
                "Accountants",
                "Managers",
                "Drivers",
                "Sales staff",
                "IT staff",
                "High skill tech staff",
                "Medicine staff",
                "Other"
            ]
        )

        organization = st.selectbox(
            "Organization Type",
            [
                "Business Entity Type 3",
                "Self-employed",
                "Government",
                "School",
                "University",
                "Medicine",
                "Business Entity Type 2",
                "Other"
            ]
        )

    st.divider()
    st.subheader("4. Assets and Housing")

    col1, col2 = st.columns(2)

    with col1:
        owns_car = st.selectbox(
            "Owns a Car?", ["Y", "N"]
        )

        owns_property = st.selectbox(
            "Owns Property?", ["Y", "N"]
        )

    with col2:
        housing = st.selectbox(
            "Housing Type",
            [
                "House / apartment",
                "Rented apartment",
                "With parents",
                "Municipal apartment",
                "Office apartment",
                "Co-op apartment"
            ]
        )

        contract = st.selectbox(
            "Loan Type",
            ["Cash loans", "Revolving loans"]
        )

    st.divider()

    submitted = st.form_submit_button(
        "🔍 Predict Default Risk",
        use_container_width=True
    )

# ---------------- PREDICTION ----------------

if submitted:

    if income <= 0 or credit <= 0 or annuity <= 0:
        st.error(
            "Please enter positive values for income, "
            "loan amount and annual repayment."
        )

    elif goods_price <= 0:
        st.error("Please enter a positive goods price.")

    elif employment_years > age:
        st.error("Years employed cannot exceed the applicant's age.")

    else:

        # Convert user-friendly values to dataset format.
        applicant = {
            "AMT_INCOME_TOTAL": income,
            "AMT_CREDIT": credit,
            "AMT_ANNUITY": annuity,
            "AMT_GOODS_PRICE": goods_price,
            "CNT_CHILDREN": children,
            "CNT_FAM_MEMBERS": family_members,
            "CODE_GENDER": gender,
            "NAME_FAMILY_STATUS": family_status,
            "NAME_EDUCATION_TYPE": education,
            "NAME_INCOME_TYPE": income_type,
            "DAYS_BIRTH": -age * 365,
            "DAYS_EMPLOYED": -employment_years * 365,
            "OCCUPATION_TYPE": (
                occupation if occupation != "Other" else None
            ),
            "ORGANIZATION_TYPE": (
                organization if organization != "Other" else None
            ),
            "FLAG_OWN_CAR": owns_car,
            "FLAG_OWN_REALTY": owns_property,
            "NAME_HOUSING_TYPE": housing,
            "NAME_CONTRACT_TYPE": contract
        }

        with st.spinner("Assessing applicant credit risk..."):

            try:
                response = requests.post(
                    API_URL,
                    json=applicant,
                    timeout=30
                )

                response.raise_for_status()
                result = response.json()

                probability = result["default_probability"]
                prediction = result["prediction"]
                risk = result["risk_category"]

                # Display SHAP explanation
                st.subheader("Why did the model make this prediction?")

                top_features = pd.DataFrame(result["top_features"])

                top_features = top_features[
                ["feature", "shap_value", "impact"]
                ]

                st.dataframe(
                top_features,
                use_container_width=True,
                hide_index=True
                )

                st.caption(
                "SHAP values show how each feature influences the model's prediction. "
                "Positive values increase the model's default-risk score; negative "
                "values decrease it. These are not causal effects."
                )

                st.divider()
                st.subheader("5. Credit Risk Prediction")

                col1, col2 = st.columns(2)

                with col1:
                    st.metric(
                        "Default Probability",
                        f"{probability * 100:.2f}%"
                    )

                    st.progress(
                        max(0.0, min(1.0, probability))
                    )

                with col2:
                    if prediction == 1:
                        st.error(f"⚠️ {risk}")
                    else:
                        st.success(f"✅ {risk}")

                    st.write(
                        f"Classification threshold: 70%"
                    )

                st.caption(
                    "This category is based on the model's "
                    "0.70 probability threshold. A lower-risk "
                    "classification does not mean zero risk."
                )

                with st.expander("View prediction details"):
                    st.write("Prediction class:", prediction)
                    st.write(
                        "Default probability:",
                        f"{probability * 100:.2f}%"
                    )
                    st.write("Risk category:", risk)

                st.warning(
                    "Prototype limitation: Several model features, "
                    "including external credit scores and credit-history "
                    "variables, are not collected here. They are imputed "
                    "using training data. This output is for educational "
                    "demonstration, not an actual lending decision."
                )

            except requests.exceptions.ConnectionError:
                st.error(
                    "Cannot connect to the prediction API. "
                    "Please start the FastAPI server."
                )

            except requests.exceptions.RequestException as e:
                st.error(f"API request failed: {e}")

            except (KeyError, ValueError) as e:
                st.error(f"Unexpected API response: {e}")

# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "Developed using Python, XGBoost, FastAPI, Streamlit "
    "and Explainable AI techniques."
)
