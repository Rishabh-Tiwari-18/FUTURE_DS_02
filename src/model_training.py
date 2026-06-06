import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

def train_models(df_ml):

    X = df_ml.drop(
        ["customerID","Churn"],
        axis=1
    )

    y = df_ml["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    lr = LogisticRegression(max_iter=1000)

    lr.fit(X_train, y_train)

    rf = RandomForestClassifier(
        n_estimators=300,
        random_state=42
    )

    rf.fit(X_train, y_train)

    joblib.dump(
        lr,
        "models/logistic_regression.pkl"
    )

    joblib.dump(
        rf,
        "models/random_forest.pkl"
    )

    return (
        lr,
        rf,
        X_train,
        X_test,
        y_train,
        y_test,
        X
    )