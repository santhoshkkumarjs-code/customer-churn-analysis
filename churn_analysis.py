"""Customer churn analysis (IBM Telco sample data). Run: python churn_analysis.py"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("Telco-Customer-Churn.csv")

# 1. Clean: TotalCharges is read as text because new customers have blank values
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)

# 2. Create a 1/0 churn flag and tenure bands
df["churn_flag"] = np.where(df["Churn"] == "Yes", 1, 0)
df["tenure_band"] = pd.cut(df["tenure"], bins=[-1, 12, 24, 48, 72],
                           labels=["0-12", "13-24", "25-48", "49-72"])

print(f"Customers: {len(df)}")
print(f"Overall churn: {df['churn_flag'].mean():.1%}")

# 3. Churn rate by group, with one chart each
for col in ["Contract", "tenure_band", "PaymentMethod", "TechSupport","InternetService"]:
    rate = df.groupby(col, observed=True)["churn_flag"].mean().mul(100).round(1)
    print(f"\nChurn % by {col}\n{rate.to_string()}")
    ax = rate.plot(kind="barh", title=f"Churn rate (%) by {col}")
    ax.bar_label(ax.containers[0])
    plt.tight_layout()
    plt.savefig(f"churn_by_{col}.png", dpi=120)
    plt.close()
print(df.groupby(["InternetService", "Contract"])["churn_flag"].mean().mul(100).round(1))