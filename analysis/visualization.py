import pandas as pd
import matplotlib.pyplot as plt

from data_loading import load_data


def plot_attrition(df):

    attrition_count = df["Attrition"].value_counts()

    plt.figure(figsize=(7, 5))
    plt.bar(attrition_count.index, attrition_count.values)

    plt.title("Employee Attrition Analysis")
    plt.xlabel("Attrition")
    plt.ylabel("Number of Employees")

    plt.show()


def plot_department_attrition(df):

    department_count = (
        df[df["Attrition"] == "Yes"]["Department"].value_counts()
    )

    plt.figure(figsize=(8, 5))
    plt.bar(department_count.index, department_count.values)

    plt.title("Department-wise Employee Attrition")
    plt.xlabel("Department")
    plt.ylabel("Number of Employees")

    plt.show()


def plot_jobrole_attrition(df):

    jobrole_count = (
        df[df["Attrition"] == "Yes"]["JobRole"].value_counts()
    )

    plt.figure(figsize=(10, 5))
    plt.bar(jobrole_count.index, jobrole_count.values)

    plt.title("Job Role-wise Employee Attrition")
    plt.xlabel("Job Role")
    plt.ylabel("Number of Employees")

    plt.xticks(rotation=45)
    plt.tight_layout()

    plt.show()


if __name__ == "__main__":

    df = load_data()

    plot_attrition(df)
    plot_department_attrition(df)
    plot_jobrole_attrition(df)