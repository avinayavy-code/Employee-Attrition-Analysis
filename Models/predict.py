
import joblib
import pandas as pd


def predict_attrition():

    model = joblib.load("Models/attrition_model.pkl")

    employee = {
        "Age": 30,
        "BusinessTravel": "Travel_Rarely",
        "DailyRate": 800,
        "Department": "Research & Development",
        "DistanceFromHome": 5,
        "Education": 3,
        "EducationField": "Life Sciences",
        "EnvironmentSatisfaction": 2,
        "Gender": "Male",
        "HourlyRate": 65,
        "JobInvolvement": 3,
        "JobLevel": 2,
        "JobRole": "Research Scientist",
        "JobSatisfaction": 2,
        "MaritalStatus": "Single",
        "MonthlyIncome": 5000,
        "MonthlyRate": 15000,
        "NumCompaniesWorked": 2,
        "OverTime": "Yes",
        "PercentSalaryHike": 15,
        "PerformanceRating": 3,
        "RelationshipSatisfaction": 3,
        "StockOptionLevel": 1,
        "TotalWorkingYears": 8,
        "TrainingTimesLastYear": 2,
        "WorkLifeBalance": 2,
        "YearsAtCompany": 4,
        "YearsInCurrentRole": 2,
        "YearsSinceLastPromotion": 1,
        "YearsWithCurrManager": 3
    }

    employee_df = pd.DataFrame([employee])

    prediction = model.predict(employee_df)
    probability = model.predict_proba(employee_df)

    print("\nEMPLOYEE ATTRITION PREDICTION")

    if prediction[0] == 1:
        print("Prediction: Employee may LEAVE")
    else:
        print("Prediction: Employee may STAY")

    print(
        "\nProbability of Staying:",
        round(probability[0][0] * 100, 2), "%"
    )

    print(
        "Probability of Leaving:",
        round(probability[0][1] * 100, 2), "%"
    )


if __name__ == "__main__":
    predict_attrition()
