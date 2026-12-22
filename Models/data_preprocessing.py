
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from analysis.data_loading import load_data


def preprocess_data():

    df = load_data()

    df = df.drop(
        columns=[
            "EmployeeCount",
            "EmployeeNumber",
            "Over18",
            "StandardHours"
        ]
    )

    X = df.drop("Attrition", axis=1)

    y = df["Attrition"].map({
        "Yes": 1,
        "No": 0
    })

    categorical_columns = X.select_dtypes(
    include=["object", "str"]
    ).columns.tolist()

    numerical_columns = X.select_dtypes(
    exclude=["object", "str"]
    ).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_columns
            ),
            (
                "numerical",
                "passthrough",
                numerical_columns
            )
        ]
    )

    return X, y, preprocessor


if __name__ == "__main__":

    X, y, preprocessor = preprocess_data()

    print("Preprocessing Completed!")
    print("\nInput Data Shape:", X.shape)
    print("\nTarget Data Shape:", y.shape)
    print("\nCategorical Columns:", X.select_dtypes(
        include="object"
    ).columns.tolist())
    print("\nAttrition Values:")
    print(y.value_counts())
