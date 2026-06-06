import os
import pandas as pd

from src.data_preprocessing import load_and_clean_data
from src.feature_engineering import encode_features
from src.eda import generate_eda
from src.model_training import train_models
from src.model_evaluation import evaluate_model

os.makedirs("outputs", exist_ok=True)
os.makedirs("models", exist_ok=True)

df = load_and_clean_data(
    "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

generate_eda(df)

df_ml, _ = encode_features(df)

(
    lr,
    rf,
    X_train,
    X_test,
    y_train,
    y_test,
    X
) = train_models(df_ml)

importance = evaluate_model(
    rf,
    X_test,
    y_test,
    X
)

risk_scores = rf.predict_proba(X)[:,1]

risk_df = pd.DataFrame({
    "CustomerID": df["customerID"],
    "ChurnProbability": risk_scores
})

risk_df.sort_values(
    by="ChurnProbability",
    ascending=False
).to_csv(
    "outputs/churn_risk_customers.csv",
    index=False
)

from src.retention_dashboard import create_dashboard

create_dashboard(
    df,
    importance
)