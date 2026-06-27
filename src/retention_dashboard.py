# retention_dashboard.py
# Professional dashboard replacement
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.gridspec import GridSpec

def create_dashboard(df, importance):
    total=len(df)
    churn=(df["Churn"]=="Yes").sum()
    churn_rate=churn/total*100
    retained=total-churn
    contract=df.groupby("Contract")["Churn"].apply(lambda x:(x=="Yes").mean()*100)
    payment=df.groupby("PaymentMethod")["Churn"].apply(lambda x:(x=="Yes").mean()*100)
    internet=df.groupby("InternetService")["Churn"].apply(lambda x:(x=="Yes").mean()*100)
    plt.style.use("dark_background")
    fig=plt.figure(figsize=(24,16),facecolor="#0B1020")
    gs=GridSpec(4,4,figure=fig,height_ratios=[0.8,2,2,2])
    fig.suptitle("Customer Retention & Churn Analytics Dashboard",fontsize=26,fontweight="bold")
    colors=["#2563EB","#DC2626","#16A34A","#9333EA"]
    vals=[("Customers",f"{total:,}"),("Churn Rate",f"{churn_rate:.2f}%"),("Retained",f"{retained:,}"),("Top Driver",importance.iloc[0]["Feature"])]
    for i,(t,v) in enumerate(vals):
        ax=fig.add_subplot(gs[0,i]);ax.set_facecolor(colors[i]);ax.set_xticks([]);ax.set_yticks([])
        [s.set_visible(False) for s in ax.spines.values()]
        ax.text(.5,.65,t,ha="center",fontsize=16,fontweight="bold");ax.text(.5,.25,v,ha="center",fontsize=18,fontweight="bold")
    ax=fig.add_subplot(gs[1,0]);df["Churn"].value_counts().plot(kind="pie",autopct="%1.1f%%",wedgeprops={"width":0.45},ax=ax);ax.set_ylabel("")
    ax=fig.add_subplot(gs[1,1]);sns.barplot(x=contract.values,y=contract.index,palette="viridis",ax=ax)
    ax=fig.add_subplot(gs[1,2]);sns.barplot(x=payment.values,y=payment.index,palette="magma",ax=ax)
    ax=fig.add_subplot(gs[1,3]);sns.barplot(x=internet.values,y=internet.index,palette="crest",ax=ax)
    ax=fig.add_subplot(gs[2,0:2]);sns.histplot(df,x="tenure",hue="Churn",bins=30,ax=ax)
    ax=fig.add_subplot(gs[2,2]);sns.boxplot(data=df,x="Churn",y="MonthlyCharges",ax=ax)
    ax=fig.add_subplot(gs[2,3]);sns.barplot(data=importance.head(10),x="Importance",y="Feature",palette="rocket",ax=ax)
    ax=fig.add_subplot(gs[3,0:2]);sns.scatterplot(data=df.sample(min(1000,len(df)),random_state=42),x="tenure",y="MonthlyCharges",hue="Churn",ax=ax)
    ax=fig.add_subplot(gs[3,2:4]);ax.axis("off");ax.text(0,1,f"Customers: {total}\nChurn Rate: {churn_rate:.2f}%\n\nRecommendations\n• Promote long-term contracts\n• Reduce early churn\n• Target high-risk customers",va="top",fontsize=14,bbox=dict(boxstyle="round",facecolor="#1f2937"))
    plt.tight_layout(rect=[0,0,1,.96]);plt.savefig("outputs/retention_dashboard.png",dpi=300,bbox_inches="tight");plt.close()
