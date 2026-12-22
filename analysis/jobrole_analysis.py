from data_loading import load_data


def analyse_jobrole(df):

    total_employees = df.groupby("JobRole").size()

    employees_left = (
        df[df["Attrition"] == "Yes"]
        .groupby("JobRole")
        .size()
    )

    attrition_percentage = (
        employees_left / total_employees
    ) * 100

    print("TOTAL EMPLOYEES BY JOB ROLE")
    print(total_employees)

    print("\nEMPLOYEES WHO LEFT BY JOB ROLE")
    print(employees_left)

    print("\nJOB ROLE-WISE ATTRITION PERCENTAGE")
    print(attrition_percentage.round(2))

    print("\nJOB ROLE WITH HIGHEST ATTRITION")
    print(attrition_percentage.idxmax())


if __name__ == "__main__":

    df = load_data()

    analyse_jobrole(df)
    