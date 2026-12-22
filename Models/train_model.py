
import joblib
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from Models.data_splitting import split_data


def train_model():

    X_train, X_test, y_train, y_test, preprocessor = split_data()

    model = Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ))
    ])

    model.fit(X_train, y_train)

    joblib.dump(model, "Models/attrition_model.pkl")

    print("\nModel Training Completed!")
    print("Model saved successfully!")


if __name__ == "__main__":
    train_model()
