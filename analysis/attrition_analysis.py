import pandas as pd
from data_loading import load_data


def analyse_attrition(df):

    attrition_count = df["Attrition"].value_counts()

    attrition_percentage = (
        df["Attrition"].value_counts(normalize=True) * 100
    )

    print("EMPLOYEE ATTRITION COUNT")
    print(attrition_count)

    print("\nEMPLOYEE ATTRITION PERCENTAGE")
    print(attrition_percentage.round(2))


if __name__ == "__main__":

    df = load_data()

    analyse_attrition(df)