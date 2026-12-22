import pandas as pd
from data_loading import load_data


def clean_data(df):

    print("Missing Values:")
    print(df.isnull().sum().sum())

    print("\nDuplicate Rows:")
    print(df.duplicated().sum())

    df = df.drop_duplicates()

    return df


if __name__ == "__main__":

    df = load_data()

    cleaned_df = clean_data(df)

    print("\nData Cleaning Completed!")
    print("Original Dataset Shape:", df.shape)
    print("Cleaned Dataset Shape:", cleaned_df.shape)