
from sklearn.model_selection import train_test_split
from Models.data_preprocessing import preprocess_data


def split_data():

    X, y, preprocessor = preprocess_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("Data Splitting Completed!")

    print("\nTraining Data:", X_train.shape)
    print("Testing Data:", X_test.shape)

    print("\nTraining Target:", y_train.shape)
    print("Testing Target:", y_test.shape)

    return X_train, X_test, y_train, y_test, preprocessor


if __name__ == "__main__":
    split_data()
