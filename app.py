
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Employee Attrition Analysis",
    page_icon="📊",
    layout="centered"
)

st.title("Employee Attrition Analysis")
st.subheader("AI-Powered HR Analytics System")

st.write(
    "Enter five basic employee details "
    "to predict whether an employee may stay or leave."
)

# Load trained machine learning model
model = joblib.load("Models/attrition_model.pkl")

# Load dataset
df = pd.read_csv("Dataset/employee_dataset.csv")

# Remove unnecessary columns
df = df.drop(
    columns=[
        "Attrition",
        "EmployeeCount",
        "EmployeeNumber",
        "Over18",
        "StandardHours"
    ]
)

# Fill remaining employee details with typical values
employee = {}

for column in df.columns:

    if (
        pd.api.types.is_object_dtype(df[column])
        or pd.api.types.is_string_dtype(df[column])
    ):
        employee[column] = df[column].mode()[0]

    else:
        employee[column] = df[column].median()


# Employee input section
st.header("Employee Details")

age = st.number_input(
    "Age",
    min_value=18,
    max_value=60,
    value=30
)

department = st.selectbox(
    "Department",
    [
        "Sales",
        "Research & Development",
        "Human Resources"
    ]
)

job_role = st.selectbox(
    "Job Role",
    [
        "Sales Executive",
        "Research Scientist",
        "Laboratory Technician",
        "Manufacturing Director",
        "Healthcare Representative",
        "Manager",
        "Sales Representative",
        "Research Director",
        "Human Resources"
    ]
)

monthly_income = st.number_input(
    "Monthly Income",
    min_value=1000,
    max_value=20000,
    value=5000
)

overtime = st.selectbox(
    "Overtime",
    ["Yes", "No"]
)

st.info(
    "Other employee details are automatically "
    "filled using typical values from the dataset."
)


# Prediction section
if st.button("Predict Attrition"):

    employee["Age"] = age
    employee["Department"] = department
    employee["JobRole"] = job_role
    employee["MonthlyIncome"] = monthly_income
    employee["OverTime"] = overtime

    employee_df = pd.DataFrame([employee])

    prediction = model.predict(employee_df)

    probability = model.predict_proba(employee_df)

    st.header("Prediction Result")

    if prediction[0] == 1:

        st.error("Employee may LEAVE")

    else:

        st.success("Employee may STAY")

    st.subheader("Prediction Probabilities")

    st.write(
        "Probability of Staying:",
        f"{probability[0][0] * 100:.2f}%"
    )

    st.write(
        "Probability of Leaving:",
        f"{probability[0][1] * 100:.2f}%"
    )
