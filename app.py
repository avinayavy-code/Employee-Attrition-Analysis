
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib

st.set_page_config(
    page_title="Employee Attrition Analysis",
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


def calculate_attrition(data, column):
    result = data.groupby(column, observed=True).agg(
        Total_Employees=("Attrition", "size"),
        Employees_Left=("Attrition", lambda x: (x == "Yes").sum())
    )

    result["Attrition_Rate"] = (
        result["Employees_Left"] /
        result["Total_Employees"] * 100
    )

    return result.round(2)


def show_factor_analysis(data, column, title):
    result = calculate_attrition(data, column)

    st.subheader(title)

    display_result = result.rename(columns={
        "Total_Employees": "Total Employees",
        "Employees_Left": "Employees Left",
        "Attrition_Rate": "Attrition Rate (%)"
    })

    st.dataframe(display_result, use_container_width=True)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(
        result.index.astype(str),
        result["Attrition_Rate"]
    )
    ax.set_title(title)
    ax.set_ylabel("Attrition Rate (%)")
    ax.set_xlabel(column)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    return result


st.sidebar.title("Employee Attrition Analysis")

page = st.sidebar.radio(
    "Select Page",
    [
        "Root Cause Analysis",
        "Dashboard",
        "Department Analysis",
        "Job Role Analysis",
        "Employee Prediction",
        "About Project"
    ]
)


# ROOT CAUSE ANALYSIS

if page == "Root Cause Analysis":

    st.title("🔍 Employee Attrition - Root Cause Analysis")

    st.write(
        "This page analyses employee data to identify factors "
        "associated with employees leaving the company."
    )

    st.warning(
        "The dataset records whether employees left or stayed. "
        "It does not record their exact reasons for leaving. "
        "These results show associations, not confirmed causes."
    )

    total_employees = len(df)
    employees_left = (df["Attrition"] == "Yes").sum()
    attrition_rate = employees_left / total_employees * 100

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Employees", total_employees)
    col2.metric("Employees Left", employees_left)
    col3.metric("Attrition Rate", f"{attrition_rate:.2f}%")

    st.divider()

    st.header("1. Overtime Analysis")
    show_factor_analysis(
        df,
        "OverTime",
        "Attrition Based on Overtime"
    )

    st.divider()

    st.header("2. Monthly Income Analysis")

    salary_df = df.copy()

    salary_df["Salary_Group"] = pd.cut(
        salary_df["MonthlyIncome"],
        bins=[0, 3000, 6000, 10000, float("inf")],
        labels=["Low", "Medium", "High", "Very High"]
    )

    show_factor_analysis(
        salary_df,
        "Salary_Group",
        "Attrition Based on Monthly Income"
    )

    st.divider()

    st.header("3. Job Satisfaction Analysis")
    show_factor_analysis(
        df,
        "JobSatisfaction",
        "Attrition Based on Job Satisfaction"
    )

    st.divider()

    st.header("4. Work-Life Balance Analysis")
    show_factor_analysis(
        df,
        "WorkLifeBalance",
        "Attrition Based on Work-Life Balance"
    )

    st.divider()

    st.header("5. Years at Company Analysis")

    experience_df = df.copy()

    experience_df["Experience_Group"] = pd.cut(
        experience_df["YearsAtCompany"],
        bins=[-1, 2, 5, 10, float("inf")],
        labels=["0-2 Years", "3-5 Years", "6-10 Years", "Above 10 Years"]
    )

    show_factor_analysis(
        experience_df,
        "Experience_Group",
        "Attrition Based on Years at Company"
    )

    st.divider()

    st.header("6. Years Since Last Promotion Analysis")

    promotion_df = df.copy()

    promotion_df["Promotion_Group"] = pd.cut(
        promotion_df["YearsSinceLastPromotion"],
        bins=[-1, 1, 3, 5, float("inf")],
        labels=["0-1 Years", "2-3 Years", "4-5 Years", "Above 5 Years"]
    )

    show_factor_analysis(
        promotion_df,
        "Promotion_Group",
        "Attrition Based on Years Since Last Promotion"
    )

    st.divider()

    st.header("7. Environment Satisfaction Analysis")
    show_factor_analysis(
        df,
        "EnvironmentSatisfaction",
        "Attrition Based on Environment Satisfaction"
    )

    st.divider()

    st.header("8. Relationship Satisfaction Analysis")
    show_factor_analysis(
        df,
        "RelationshipSatisfaction",
        "Attrition Based on Relationship Satisfaction"
    )

    st.divider()

    st.header("Key Findings")

    factors = [
        ("OverTime", "Overtime"),
        ("Salary_Group", "Monthly Income"),
        ("JobSatisfaction", "Job Satisfaction"),
        ("WorkLifeBalance", "Work-Life Balance"),
        ("Experience_Group", "Years at Company"),
        ("Promotion_Group", "Years Since Last Promotion"),
        ("EnvironmentSatisfaction", "Environment Satisfaction"),
        ("RelationshipSatisfaction", "Relationship Satisfaction")
    ]

    finding_data = []

    analysis_data = {
        "OverTime": df,
        "Salary_Group": salary_df,
        "JobSatisfaction": df,
        "WorkLifeBalance": df,
        "Experience_Group": experience_df,
        "Promotion_Group": promotion_df,
        "EnvironmentSatisfaction": df,
        "RelationshipSatisfaction": df
    }

    for column, label in factors:
        result = calculate_attrition(
            analysis_data[column],
            column
        )

        valid_result = result.dropna(
            subset=["Attrition_Rate"]
        )

        if not valid_result.empty:
            highest_group = valid_result["Attrition_Rate"].idxmax()
            highest_rate = valid_result.loc[
                highest_group, "Attrition_Rate"
            ]

            finding_data.append({
                "Factor": label,
                "Group": str(highest_group),
                "Attrition Rate (%)": highest_rate
            })

    findings_df = pd.DataFrame(finding_data)

    st.dataframe(
        findings_df,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.header("Possible Retention Actions")

    st.write("Companies can consider the following actions:")

    st.markdown("""
    - Review overtime and employee workloads.
    - Provide fair salary and benefits.
    - Improve employee satisfaction.
    - Support a healthy work-life balance.
    - Provide career growth and promotion opportunities.
    - Improve the workplace environment.
    - Build better relationships between managers and employees.
    """)


# DASHBOARD

elif page == "Dashboard":

    st.title("📊 Employee Attrition Dashboard")

    total = len(df)
    left = (df["Attrition"] == "Yes").sum()
    stayed = (df["Attrition"] == "No").sum()
    rate = left / total * 100

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Employees", total)
    col2.metric("Employees Left", left)
    col3.metric("Employees Stayed", stayed)
    col4.metric("Attrition Rate", f"{rate:.2f}%")

    st.divider()

    st.subheader("Overall Employee Attrition")

    attrition_counts = df["Attrition"].value_counts()

    fig, ax = plt.subplots()
    ax.bar(
        attrition_counts.index,
        attrition_counts.values
    )
    ax.set_xlabel("Attrition")
    ax.set_ylabel("Number of Employees")
    ax.set_title("Employees Left vs Stayed")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Department Distribution")

    department_counts = df["Department"].value_counts()

    fig, ax = plt.subplots()
    ax.bar(
        department_counts.index,
        department_counts.values
    )
    ax.set_xlabel("Department")
    ax.set_ylabel("Number of Employees")
    ax.set_title("Employees by Department")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Job Role Distribution")

    jobrole_counts = df["JobRole"].value_counts()

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(
        jobrole_counts.index,
        jobrole_counts.values
    )
    ax.set_xlabel("Job Role")
    ax.set_ylabel("Number of Employees")
    ax.set_title("Employees by Job Role")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)


# DEPARTMENT ANALYSIS

elif page == "Department Analysis":

    st.title("🏢 Department Analysis")

    result = calculate_attrition(df, "Department")

    st.subheader("Department-wise Attrition")

    display_result = result.rename(columns={
        "Total_Employees": "Total Employees",
        "Employees_Left": "Employees Left",
        "Attrition_Rate": "Attrition Rate (%)"
    })

    st.dataframe(display_result, use_container_width=True)

    fig, ax = plt.subplots()

    ax.bar(
        result.index.astype(str),
        result["Attrition_Rate"]
    )

    ax.set_xlabel("Department")
    ax.set_ylabel("Attrition Rate (%)")
    ax.set_title("Department-wise Attrition Rate")

    st.pyplot(fig)
    plt.close(fig)


# JOB ROLE ANALYSIS

elif page == "Job Role Analysis":

    st.title("👨‍💼 Job Role Analysis")

    result = calculate_attrition(df, "JobRole")

    st.subheader("Job Role-wise Attrition")

    display_result = result.rename(columns={
        "Total_Employees": "Total Employees",
        "Employees_Left": "Employees Left",
        "Attrition_Rate": "Attrition Rate (%)"
    })

    st.dataframe(display_result, use_container_width=True)

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.bar(
        result.index.astype(str),
        result["Attrition_Rate"]
    )

    ax.set_xlabel("Job Role")
    ax.set_ylabel("Attrition Rate (%)")
    ax.set_title("Job Role-wise Attrition Rate")

    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)


# EMPLOYEE PREDICTION

elif page == "Employee Prediction":

    st.title("🤖 Employee Attrition Prediction")

    st.write(
        "Enter employee details to estimate the possibility "
        "of employee attrition."
    )

    age = st.number_input(
        "Age",
        min_value=18,
        max_value=60,
        value=30
    )

    department = st.selectbox(
        "Department",
        sorted(df["Department"].dropna().unique())
    )

    job_role = st.selectbox(
        "Job Role",
        sorted(df["JobRole"].dropna().unique())
    )

    monthly_income = st.number_input(
        "Monthly Income",
        min_value=1000,
        max_value=20000,
        value=5000
    )

    overtime = st.selectbox(
        "OverTime",
        ["Yes", "No"]
    )

    if st.button("Predict Attrition"):

        prediction_df = df.drop(
            columns=[
                "Attrition",
                "EmployeeCount",
                "EmployeeNumber",
                "Over18",
                "StandardHours"
            ],
            errors="ignore"
        )

        input_data = {}

        for column in prediction_df.columns:

            if pd.api.types.is_numeric_dtype(prediction_df[column]):
                input_data[column] = prediction_df[column].median()
            else:
                input_data[column] = prediction_df[column].mode()[0]

        input_data["Age"] = age
        input_data["Department"] = department
        input_data["JobRole"] = job_role
        input_data["MonthlyIncome"] = monthly_income
        input_data["OverTime"] = overtime

        input_df = pd.DataFrame([input_data])

        prediction = model.predict(input_df)[0]
        probabilities = model.predict_proba(input_df)[0]

        leave_probability = probabilities[1] * 100
        stay_probability = probabilities[0] * 100

        st.subheader("Prediction Result")

        if prediction == 1:
            st.error("The model predicts that this employee may leave.")
        else:
            st.success("The model predicts that this employee may stay.")

        col1, col2 = st.columns(2)

        col1.metric(
            "Leave Probability",
            f"{leave_probability:.2f}%"
        )

        col2.metric(
            "Stay Probability",
            f"{stay_probability:.2f}%"
        )

        st.progress(int(round(leave_probability)))

        st.warning(
            "This is an educational model estimate, not a guarantee "
            "of an employee's future decision."
        )


# ABOUT PROJECT

elif page == "About Project":

    st.title("📘 About the Project")

    st.header("Employee Attrition Analysis - AI-Powered HR Analytics System")

    st.write("""
    Employee Attrition Analysis is a data analytics and machine learning
    project.

    The main aim is to analyse employee information, identify patterns
    associated with attrition, and estimate whether an employee may leave
    the company.
    """)

    st.subheader("Technologies Used")

    st.markdown("""
    - Python
    - Pandas
    - Matplotlib
    - Scikit-learn
    - Streamlit
    - Machine Learning
    """)

    st.subheader("Project Modules")

    st.markdown("""
    1. Data Loading
    2. Data Cleaning
    3. Exploratory Data Analysis
    4. Root Cause Analysis
    5. Machine Learning Prediction
    6. Interactive Dashboard
    """)

    st.subheader("Project Objective")

    st.write("""
    To help understand employee attrition patterns and support
    organisations in planning employee retention strategies.
    """)

    st.info(
        "The dataset shows whether an employee left or stayed. "
        "It does not directly provide the employee's actual reason for leaving."
    )
