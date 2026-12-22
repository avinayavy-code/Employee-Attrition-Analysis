import pandas as pd

df = pd.read_csv("Dataset/employee_dataset.csv")

print("FIRST FIVE EMPLOYEE RECORDS")
print(df.head())

print("\nDATASET SHAPE")
print(df.shape)

print("\nDATASET COLUMNS")
print(df.columns)

print("\nDATASET INFORMATION")
df.info()

print("\nMISSING VALUES")
print(df.isnull().sum())

print("\nEMPLOYEE ATTRITION COUNT")
print(df["Attrition"].value_counts())

print("\nEMPLOYEE ATTRITION PERCENTAGE")
print(df["Attrition"].value_counts(normalize=True) * 100)