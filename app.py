
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Employee Attrition Dashboard",
    page_icon="📊",
    layout="wide"
)


@st.cache_data
def load_data():
    return pd.read_csv("Dataset/employee_dataset.csv")


@st.cache_resource
def load_model():
    return joblib.load("Models/attrition_model.pkl")


df = load_data()
model = load_model()


# Sidebar navigation
st.sidebar.title("📊 HR Analytics")
st.sidebar.write("Employee Attrition System")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Department Analysis",
        "Job Role Analysis",
        "Employee Prediction",
        "About Project"
    ]
)


# Dashboard
if page == "Dashboard":

    st.title("📊 Employee Attrition Dashboard")

    st.write(
        "An overview of employee attrition and workforce statistics."
    )

    total_employees = len(df)
    employees_left = (df["Attrition"] == "Yes").sum()
    employees_stayed = (df["Attrition"] == "No").sum()
    attrition_rate = employees_left / total_employees * 100

    # KPI cards
    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Employees", total_employees)
    col2.metric("Employees Left", employees_left)
    col3.metric("Employees Stayed", employees_stayed)
    col4.metric("Attrition Rate", f"{attrition_rate:.2f}%")

    st.divider()

    # Overall attrition chart
    st.subheader("Overall Employee Attrition")

    attrition_count = df["Attrition"].value_counts()

    st.bar_chart(attrition_count)

    st.divider()

    # Additional information
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Department Distribution")
        department_count = df["Department"].value_counts()
        st.bar_chart(department_count)

    with col2:
        st.subheader("Job Role Distribution")
        jobrole_count = df["JobRole"].value_counts()
        st.bar_chart(jobrole_count)


# Department Analysis
elif page == "Department Analysis":

    st.title("🏢 Department-wise Attrition Analysis")

    department_total = df.groupby("Department").size()

    department_left = (
        df[df["Attrition"] == "Yes"]
        .groupby("Department")
        .size()
    )

    department_rate = (
        department_left / department_total * 100
    ).fillna(0)

    result = pd.DataFrame({
        "Total Employees": department_total,
        "Employees Left": department_left,
        "Attrition Rate (%)": department_rate
    }).fillna(0)

    st.subheader("Department Statistics")
    st.dataframe(result, use_container_width=True)

    st.subheader("Department-wise Attrition Rate")
    st.bar_chart(result["Attrition Rate (%)"])


# Job Role Analysis
elif page == "Job Role Analysis":

    st.title("💼 Job Role-wise Attrition Analysis")

    role_total = df.groupby("JobRole").size()

    role_left = (
        df[df["Attrition"] == "Yes"]
        .groupby("JobRole")
        .size()
    )

    role_rate = (
        role_left / role_total * 100
    ).fillna(0)

    result = pd.DataFrame({
        "Total Employees": role_total,
        "Employees Left": role_left,
        "Attrition Rate (%)": role_rate
    }).fillna(0)

    st.subheader("Job Role Statistics")
    st.dataframe(result, use_container_width=True)

    st.subheader("Job Role-wise Attrition Rate")
    st.bar_chart(result["Attrition Rate (%)"])


# Employee Prediction
elif page == "Employee Prediction":

    st.title("🤖 Employee Attrition Prediction")

    st.write(
        "Enter employee details to estimate the possibility "
        "of the employee leaving the company."
    )

    # Remove unnecessary columns
    input_df = df.drop(
        columns=[
            "Attrition",
            "EmployeeCount",
            "EmployeeNumber",
            "Over18",
            "StandardHours"
        ]
    )

    # Fill other columns with typical dataset values
    employee = {}

    for column in input_df.columns:

        if (
            pd.api.types.is_object_dtype(input_df[column])
            or pd.api.types.is_string_dtype(input_df[column])
        ):
            employee[column] = input_df[column].mode()[0]

        else:
            employee[column] = input_df[column].median()

    st.subheader("Enter Employee Details")

    col1, col2 = st.columns(2)

    with col1:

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
            sorted(df["JobRole"].unique())
        )

    with col2:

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
        "Other employee details are automatically filled "
        "using typical values from the dataset."
    )

    if st.button("Predict Attrition", type="primary"):

        employee["Age"] = age
        employee["Department"] = department
        employee["JobRole"] = job_role
        employee["MonthlyIncome"] = monthly_income
        employee["OverTime"] = overtime

        employee_df = pd.DataFrame([employee])

        prediction = model.predict(employee_df)
        probability = model.predict_proba(employee_df)

        st.divider()
        st.subheader("Prediction Result")

        if prediction[0] == 1:
            st.error("Employee may LEAVE the company.")
        else:
            st.success("Employee may STAY in the company.")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Probability of Staying",
                f"{probability[0][0] * 100:.2f}%"
            )

        with col2:
            st.metric(
                "Probability of Leaving",
                f"{probability[0][1] * 100:.2f}%"
            )

        st.caption(
            "This is an educational model estimate, not a guarantee. "
            "Other employee details use typical dataset values."
        )


# About Project
elif page == "About Project":

    st.title("ℹ️ About the Project")

    st.subheader("Employee Attrition Analysis")

    st.write(
        "This project uses employee data and machine learning "
        "to analyse employee attrition."
    )

    st.subheader("Technologies Used")

    st.write("- Python")
    st.write("- Pandas")
    st.write("- Matplotlib / Streamlit charts")
    st.write("- Scikit-learn")
    st.write("- Logistic Regression")
    st.write("- Streamlit")

    st.subheader("Machine Learning Model")

    st.write(
        "Logistic Regression is used to estimate whether "
        "an employee may leave or stay."
    )

    st.subheader("Dataset Information")

    st.write("Dataset: IBM HR Analytics Employee Attrition")
    st.write(f"Total Employees: {len(df)}")
    st.write(f"Total Features: {df.shape[1]}")

    st.warning(
        "This project is an educational prototype. "
        "Predictions should not be used alone for real HR decisions."
    )
