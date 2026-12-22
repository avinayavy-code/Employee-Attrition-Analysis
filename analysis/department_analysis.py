import pandas as pd
from data_loading import load_data


def analyse_department(df):

    department_count = df.groupby("Department").size()

    attrition_count = df[df["Attrition"] == "Yes"].groupby("Department").size()

    attrition_percentage = (attrition_count / department_count) * 100

    print("TOTAL EMPLOYEES IN EACH DEPARTMENT")
    print(department_count)

    print("\nEMPLOYEES WHO LEFT EACH DEPARTMENT")
    print(attrition_count)

    print("\nDEPARTMENT-WISE ATTRITION PERCENTAGE")
    print(attrition_percentage.round(2))


if __name__ == "__main__":

    df = load_data()

    analyse_department(df)