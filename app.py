
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import os

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Employee Attrition Analysis",
    page_icon="📊",
    layout="wide"
)

# ---------------- BLACK THEME CSS ----------------

st.markdown("""
<style>
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background-color: #000000 !important;
    color: #ffffff !important;
}

[data-testid="stHeader"] {
    background-color: #000000 !important;
}

[data-testid="stSidebar"] {
    background-color: #101010 !important;
}

[data-testid="stSidebar"] * {
    color: #ffffff !important;
}

.stMarkdown h1,
.stMarkdown h2,
.stMarkdown h3,
[data-testid="stHeading"] {
    color: #ffffff !important;
}

.stMarkdown p,
.stMarkdown li,
label {
    color: #e5e5e5 !important;
}

div[data-testid="stMetric"] {
    background: linear-gradient(135deg, #111827, #172554);
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #2563eb;
}

div[data-testid="stMetricLabel"],
div[data-testid="stMetricValue"],
div[data-testid="stMetricDelta"] {
    color: #ffffff !important;
}

.stButton button {
    background: linear-gradient(90deg, #2563eb, #7c3aed);
    color: white !important;
    border: none;
    border-radius: 8px;
    font-weight: bold;
}

.stButton button:hover {
    background: #1d4ed8;
    color: white !important;
}

input, textarea {
    background-color: #171717 !important;
    color: white !important;
}

[data-baseweb="select"] > div {
    background-color: #171717 !important;
    color: white !important;
}

[data-testid="stDataFrame"] {
    border: 1px solid #333333;
    border-radius: 10px;
}

hr {
    border-color: #333333;
}

</style>
""", unsafe_allow_html=True)


# ---------------- LOAD DATA ----------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(
    BASE_DIR, "Dataset", "employee_dataset.csv"
)

MODEL_PATH = os.path.join(
    BASE_DIR, "Models", "attrition_model.pkl"
)

@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH)
    return data

try:
    df = load_data()
except Exception as e:
    st.error(f"Unable to load dataset: {e}")
    st.stop()


# ---------------- COMMON FUNCTIONS ----------------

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


def style_chart(fig, ax, title):

    fig.patch.set_facecolor("#000000")
    ax.set_facecolor("#111111")

    ax.set_title(
        title,
        color="white",
        fontsize=14,
        fontweight="bold"
    )

    ax.tick_params(colors="white")

    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")

    for spine in ax.spines.values():
        spine.set_color("#444444")

    ax.grid(
        axis="y",
        color="#333333",
        linestyle="--",
        alpha=0.5
    )

    fig.tight_layout()


def show_factor_analysis(data, column, title):

    result = calculate_attrition(data, column)

    st.subheader(title)

    display_result = result.reset_index()

    st.dataframe(
        display_result.rename(columns={
            "Attrition_Rate": "Attrition Rate (%)"
        }),
        use_container_width=True,
        hide_index=True
    )

    fig, ax = plt.subplots(figsize=(9, 4))

    ax.bar(
        display_result[column].astype(str),
        display_result["Attrition_Rate"],
        color="#38bdf8"
    )

    ax.set_xlabel(column)
    ax.set_ylabel("Attrition Rate (%)")

    plt.xticks(rotation=25, ha="right")

    style_chart(fig, ax, title)

    st.pyplot(fig)
    plt.close(fig)

    return result


# ---------------- SIDEBAR ----------------

st.sidebar.title("📊 HR Analytics")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "Root Cause Analysis",
        "Dashboard",
        "Department Analysis",
        "Job Role Analysis",
        "Employee Prediction",
        "About Project"
    ]
)

st.sidebar.markdown("---")
st.sidebar.info("Employee Attrition Analysis System")


# ==================================================
# 1. ROOT CAUSE ANALYSIS
# ==================================================

if page == "Root Cause Analysis":

    st.title("🔍 Root Cause Analysis")

    st.write(
        "Explore employee factors associated with attrition."
    )

    st.warning(
        "This dataset shows patterns associated with employees leaving. "
        "It does not directly record each employee's reason for leaving."
    )

    st.markdown("---")

    # Overtime

    show_factor_analysis(
        df,
        "OverTime",
        "Overtime vs Attrition"
    )

    st.markdown("---")

    # Monthly Income

    df["IncomeGroup"] = pd.cut(
        df["MonthlyIncome"],
        bins=[0, 3000, 6000, 10000, float("inf")],
        labels=["Low", "Medium", "High", "Very High"]
    )

    show_factor_analysis(
        df,
        "IncomeGroup",
        "Monthly Income vs Attrition"
    )

    st.markdown("---")

    # Job Satisfaction

    show_factor_analysis(
        df,
        "JobSatisfaction",
        "Job Satisfaction vs Attrition"
    )

    st.markdown("---")

    # Work Life Balance

    show_factor_analysis(
        df,
        "WorkLifeBalance",
        "Work Life Balance vs Attrition"
    )

    st.markdown("---")

    # Years at Company

    df["ExperienceGroup"] = pd.cut(
        df["YearsAtCompany"],
        bins=[-1, 2, 5, 10, float("inf")],
        labels=["0-2 Years", "3-5 Years", "6-10 Years", "Above 10 Years"]
    )

    show_factor_analysis(
        df,
        "ExperienceGroup",
        "Years at Company vs Attrition"
    )

    st.markdown("---")

    # Years Since Last Promotion

    df["PromotionGroup"] = pd.cut(
        df["YearsSinceLastPromotion"],
        bins=[-1, 1, 3, 5, float("inf")],
        labels=["0-1 Years", "2-3 Years", "4-5 Years", "Above 5 Years"]
    )

    show_factor_analysis(
        df,
        "PromotionGroup",
        "Promotion vs Attrition"
    )

    st.markdown("---")

    # Environment Satisfaction

    show_factor_analysis(
        df,
        "EnvironmentSatisfaction",
        "Environment Satisfaction vs Attrition"
    )

    st.markdown("---")

    # Relationship Satisfaction

    show_factor_analysis(
        df,
        "RelationshipSatisfaction",
        "Relationship Satisfaction vs Attrition"
    )


# ==================================================
# 2. DASHBOARD
# ==================================================

elif page == "Dashboard":

    st.title("📊 Employee Attrition Dashboard")

    total_employees = len(df)

    employees_left = (df["Attrition"] == "Yes").sum()

    employees_stayed = (df["Attrition"] == "No").sum()

    attrition_rate = (
        employees_left / total_employees * 100
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Employees", total_employees)

    col2.metric("Employees Left", employees_left)

    col3.metric("Employees Stayed", employees_stayed)

    col4.metric("Attrition Rate", f"{attrition_rate:.2f}%")

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Employee Attrition")

        fig, ax = plt.subplots(figsize=(6, 5))

        ax.pie(
            [employees_left, employees_stayed],
            labels=["Left", "Stayed"],
            autopct="%1.1f%%",
            colors=["#ef4444", "#22c55e"],
            textprops={"color": "white"}
        )

        fig.patch.set_facecolor("#000000")
        ax.set_title("Employee Attrition Distribution", color="white")

        st.pyplot(fig)
        plt.close(fig)

    with col2:

        st.subheader("Department Distribution")

        department_count = df["Department"].value_counts()

        fig, ax = plt.subplots(figsize=(6, 5))

        ax.bar(
            department_count.index,
            department_count.values,
            color="#38bdf8"
        )

        ax.set_ylabel("Number of Employees")

        style_chart(fig, ax, "Employees by Department")

        st.pyplot(fig)
        plt.close(fig)

    st.markdown("---")

    st.subheader("Attrition by Department")

    department_result = calculate_attrition(
        df, "Department"
    )

    st.dataframe(
        department_result,
        use_container_width=True
    )

    st.markdown("---")

    st.subheader("Employee Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )


# ==================================================
# 3. DEPARTMENT ANALYSIS
# ==================================================

elif page == "Department Analysis":

    st.title("🏢 Department Analysis")

    st.write(
        "Analyze employee attrition across different departments."
    )

    department_result = calculate_attrition(
        df, "Department"
    )

    st.subheader("Department Attrition Details")

    st.dataframe(
        department_result,
        use_container_width=True
    )

    st.markdown("---")

    st.subheader("Department Attrition Rate")

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(
        department_result.index.astype(str),
        department_result["Attrition_Rate"],
        color="#a78bfa"
    )

    ax.set_xlabel("Department")
    ax.set_ylabel("Attrition Rate (%)")

    style_chart(fig, ax, "Attrition Rate by Department")

    st.pyplot(fig)
    plt.close(fig)

    st.markdown("---")

    highest_department = department_result[
        "Attrition_Rate"
    ].idxmax()

    st.success(
        f"Highest attrition rate department: {highest_department}"
    )


# ==================================================
# 4. JOB ROLE ANALYSIS
# ==================================================

elif page == "Job Role Analysis":

    st.title("👨‍💼 Job Role Analysis")

    st.write(
        "Understand attrition patterns across different job roles."
    )

    job_result = calculate_attrition(
        df, "JobRole"
    )

    st.subheader("Job Role Attrition Details")

    st.dataframe(
        job_result,
        use_container_width=True
    )

    st.markdown("---")

    st.subheader("Job Role Attrition Rate")

    fig, ax = plt.subplots(figsize=(11, 5))

    ax.bar(
        job_result.index.astype(str),
        job_result["Attrition_Rate"],
        color="#38bdf8"
    )

    ax.set_xlabel("Job Role")
    ax.set_ylabel("Attrition Rate (%)")

    plt.xticks(rotation=30, ha="right")

    style_chart(fig, ax, "Attrition Rate by Job Role")

    st.pyplot(fig)
    plt.close(fig)

    st.markdown("---")

    highest_role = job_result[
        "Attrition_Rate"
    ].idxmax()

    st.success(
        f"Highest attrition rate job role: {highest_role}"
    )


# ==================================================
# 5. EMPLOYEE PREDICTION
# ==================================================

elif page == "Employee Prediction":

    st.title("🤖 Employee Attrition Prediction")

    st.write(
        "Enter employee details to estimate the possibility of attrition."
    )

    if not os.path.exists(MODEL_PATH):

        st.error(
            "Trained model not found. Please train the model first."
        )

    else:

        try:
            model = joblib.load(MODEL_PATH)

            st.subheader("Employee Details")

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
                    sorted(df["Department"].dropna().unique())
                )

                job_role = st.selectbox(
                    "Job Role",
                    sorted(df["JobRole"].dropna().unique())
                )

            with col2:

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

            st.markdown("---")

            if st.button("Predict Attrition", use_container_width=True):

                # Start with a typical employee record.
                # This keeps the other model features consistent
                # with the training dataset.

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

                employee = prediction_df.mode(
                    dropna=False
                ).iloc[[0]].copy()

                employee["Age"] = age
                employee["Department"] = department
                employee["JobRole"] = job_role
                employee["MonthlyIncome"] = monthly_income
                employee["OverTime"] = overtime

                prediction = model.predict(employee)[0]

                if hasattr(model, "predict_proba"):

                    probability = model.predict_proba(
                        employee
                    )[0]

                    st.subheader("Prediction Result")

                    # The training process maps No=0 and Yes=1.
                    attrition_probability = probability[1] * 100

                    st.metric(
                        "Estimated Attrition Probability",
                        f"{attrition_probability:.2f}%"
                    )

                if prediction == 1:

                    st.error(
                        "Prediction: Employee may leave the company."
                    )

                else:

                    st.success(
                        "Prediction: Employee is likely to stay."
                    )

                st.info(
                    "This is an estimate from a machine learning model, "
                    "not a guarantee of what an employee will do."
                )

        except Exception as e:

            st.error(f"Prediction error: {e}")


# ==================================================
# 6. ABOUT PROJECT
# ==================================================

elif page == "About Project":

    st.title("ℹ️ About Project")

    st.markdown("""
    ## Employee Attrition Analysis – AI-Powered HR Analytics System

    ### Project Objective

    The main objective of this project is to analyze employee
    attrition and identify patterns associated with employees
    leaving an organization.

    ### Technologies Used

    - Python
    - Pandas
    - Matplotlib
    - Scikit-learn
    - Streamlit
    - Machine Learning

    ### Main Features

    1. Root Cause Analysis
    2. Employee Attrition Dashboard
    3. Department Analysis
    4. Job Role Analysis
    5. Employee Attrition Prediction

    ### Machine Learning

    Logistic Regression is used to predict employee attrition
    based on employee details.

    ### Dataset

    IBM HR Analytics Employee Attrition Dataset.

    ### Project Conclusion

    This project helps explore employee attrition patterns
    and provides an estimated prediction using machine learning.

    **Note:** The dataset shows associations, not confirmed
    reasons why individual employees leave.
    """)

    st.markdown("---")

    st.subheader("Thank You!")

    st.write("Employee Attrition Analysis Project")
