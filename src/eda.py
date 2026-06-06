import matplotlib.pyplot as plt
import seaborn as sns

def generate_eda(df):

    plt.figure(figsize=(6,6))

    df["Churn"].value_counts().plot(
        kind="pie",
        autopct="%1.1f%%"
    )

    plt.title("Customer Churn Distribution")
    plt.ylabel("")
    plt.savefig("outputs/churn_distribution.png")
    plt.close()


    contract_churn = (
        df.groupby("Contract")["Churn"]
        .apply(lambda x:(x=="Yes").mean()*100)
    )

    plt.figure(figsize=(7,5))
    contract_churn.plot(kind="bar")
    plt.title("Contract Churn")
    plt.savefig("outputs/contract_churn.png")
    plt.close()


    payment_churn = (
        df.groupby("PaymentMethod")["Churn"]
        .apply(lambda x:(x=="Yes").mean()*100)
    )

    plt.figure(figsize=(8,5))
    payment_churn.plot(kind="bar")
    plt.title("Payment Method Churn")
    plt.savefig("outputs/payment_method_churn.png")
    plt.close()


    plt.figure(figsize=(8,5))

    sns.histplot(
        data=df,
        x="tenure",
        hue="Churn",
        bins=30
    )

    plt.title("Customer Lifetime Distribution")
    plt.savefig("outputs/tenure_distribution.png")
    plt.close()


    plt.figure(figsize=(8,5))

    sns.boxplot(
        data=df,
        x="Churn",
        y="MonthlyCharges"
    )

    plt.title("Monthly Charges vs Churn")
    plt.savefig("outputs/monthly_charges_vs_churn.png")
    plt.close()


    internet_churn = (
        df.groupby("InternetService")["Churn"]
        .apply(lambda x:(x=="Yes").mean()*100)
    )

    plt.figure(figsize=(6,5))
    internet_churn.plot(kind="bar")
    plt.title("Internet Service Churn")
    plt.savefig("outputs/internet_service_churn.png")
    plt.close()