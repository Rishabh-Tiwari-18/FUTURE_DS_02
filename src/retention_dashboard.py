import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def create_dashboard(df, importance):

    contract_churn = (
        df.groupby("Contract")["Churn"]
        .apply(lambda x: (x == "Yes").mean() * 100)
    )

    payment_churn = (
        df.groupby("PaymentMethod")["Churn"]
        .apply(lambda x: (x == "Yes").mean() * 100)
    )

    internet_churn = (
        df.groupby("InternetService")["Churn"]
        .apply(lambda x: (x == "Yes").mean() * 100)
    )

    plt.style.use("ggplot")

    fig = plt.figure(figsize=(20, 14))

    fig.suptitle(
        "Customer Retention & Churn Analysis Dashboard",
        fontsize=22,
        fontweight="bold"
    )

    
    # 1. Churn Distribution
    

    ax1 = plt.subplot(3, 3, 1)

    df["Churn"].value_counts().plot(
        kind="pie",
        autopct="%1.1f%%",
        ax=ax1
    )

    ax1.set_title("Churn Distribution")
    ax1.set_ylabel("")

    
    # 2. Contract Churn
    

    ax2 = plt.subplot(3, 3, 2)

    contract_churn.plot(
        kind="bar",
        ax=ax2
    )

    ax2.set_title("Contract Type Churn")
    ax2.set_ylabel("Churn %")

    
    # 3. Payment Method Churn
    

    ax3 = plt.subplot(3, 3, 3)

    payment_churn.plot(
        kind="bar",
        ax=ax3
    )

    ax3.set_title("Payment Method Churn")
    ax3.set_ylabel("Churn %")

    
    # 4. Tenure Distribution
    

    ax4 = plt.subplot(3, 3, 4)

    sns.histplot(
        data=df,
        x="tenure",
        hue="Churn",
        bins=30,
        ax=ax4
    )

    ax4.set_title("Customer Lifetime Distribution")

    
    # 5. Monthly Charges
    

    ax5 = plt.subplot(3, 3, 5)

    sns.boxplot(
        data=df,
        x="Churn",
        y="MonthlyCharges",
        ax=ax5
    )

    ax5.set_title("Monthly Charges vs Churn")

    
    # 6. Internet Service
    

    ax6 = plt.subplot(3, 3, 6)

    internet_churn.plot(
        kind="bar",
        ax=ax6
    )

    ax6.set_title("Internet Service Churn")
    ax6.set_ylabel("Churn %")

    
    # 7. Feature Importance
    

    ax7 = plt.subplot(3, 3, 7)

    sns.barplot(
        data=importance.head(10),
        x="Importance",
        y="Feature",
        ax=ax7
    )

    ax7.set_title("Top Churn Drivers")

    
    # 8. Tenure vs Monthly Charges
    

    ax8 = plt.subplot(3, 3, 8)

    sample = df.sample(
        min(1000, len(df)),
        random_state=42
    )

    sns.scatterplot(
        data=sample,
        x="tenure",
        y="MonthlyCharges",
        hue="Churn",
        ax=ax8
    )

    ax8.set_title(
        "Tenure vs Monthly Charges"
    )

    
    # 9. Executive Summary
    

    ax9 = plt.subplot(3, 3, 9)

    ax9.axis("off")

    churn_rate = (
        (df["Churn"] == "Yes").mean()
        * 100
    )

    summary = f"""
CUSTOMER RETENTION SUMMARY

Total Customers:
{len(df):,}

Churn Rate:
{churn_rate:.2f}%

Key Drivers:
• Contract Type
• Tenure
• Monthly Charges
• Payment Method

Recommendations:
• Promote annual plans
• Improve onboarding
• Reduce early churn
• Target high-risk users
"""

    ax9.text(
        0,
        1,
        summary,
        fontsize=12,
        verticalalignment="top"
    )

    plt.tight_layout()

    plt.savefig(
        "outputs/retention_dashboard.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        "Dashboard saved: outputs/retention_dashboard.png"
    )