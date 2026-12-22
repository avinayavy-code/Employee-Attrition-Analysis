import pandas as pd

def load_data():
    df = pd.read_csv("Dataset/employee_dataset.csv")
    return df


if __name__ == "__main__":
    df = load_data()

    print("Dataset Loaded Successfully!")
    print("Dataset Shape:", df.shape)

    print("\nFirst 5 Employees:")
    print(df.head())