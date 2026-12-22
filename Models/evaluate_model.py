
import joblib
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)
from Models.data_splitting import split_data


def evaluate_model():

    X_train, X_test, y_train, y_test, preprocessor = split_data()

    model = joblib.load("Models/attrition_model.pkl")

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("\nMODEL ACCURACY")
    print(f"{accuracy * 100:.2f}%")

    print("\nCONFUSION MATRIX")
    print(confusion_matrix(y_test, predictions))

    print("\nCLASSIFICATION REPORT")
    print(classification_report(
        y_test,
        predictions,
        target_names=["Stayed", "Left"],
        zero_division=0
    ))


if __name__ == "__main__":
    evaluate_model()
