import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    roc_auc_score
)

def evaluate_model(
    rf,
    X_test,
    y_test,
    X
):

    pred = rf.predict(X_test)

    cm = confusion_matrix(
        y_test,
        pred
    )

    plt.figure(figsize=(6,5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d"
    )

    plt.title("Confusion Matrix")
    plt.savefig("outputs/confusion_matrix.png")
    plt.close()


    prob = rf.predict_proba(X_test)[:,1]

    fpr, tpr, _ = roc_curve(
        y_test,
        prob
    )

    auc = roc_auc_score(
        y_test,
        prob
    )

    plt.figure(figsize=(7,5))

    plt.plot(
        fpr,
        tpr,
        label=f"AUC={auc:.3f}"
    )

    plt.plot([0,1],[0,1],'--')

    plt.legend()

    plt.title("ROC Curve")

    plt.savefig("outputs/roc_curve.png")
    plt.close()


    importance = pd.DataFrame({
        "Feature":X.columns,
        "Importance":rf.feature_importances_
    })

    importance = importance.sort_values(
        by="Importance",
        ascending=False
    )

    plt.figure(figsize=(10,6))

    sns.barplot(
        data=importance.head(10),
        x="Importance",
        y="Feature"
    )

    plt.title("Top Churn Drivers")

    plt.savefig("outputs/feature_importance.png")
    plt.savefig("outputs/top_churn_drivers.png")

    plt.close()

    return importance