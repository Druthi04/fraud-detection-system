import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import os

os.makedirs("src/reports", exist_ok=True)

print("Loading data...")
df = pd.read_csv("src/data/train_transaction.csv")
print(f"Dataset shape: {df.shape}")

plt.style.use("seaborn-v0_8")
fig = plt.figure(figsize=(20, 24))
fig.suptitle("IEEE-CIS Fraud Detection — EDA Report\nBy Druthi", fontsize=18, fontweight="bold", y=0.98)
gs = gridspec.GridSpec(4, 2, figure=fig, hspace=0.4, wspace=0.35)

# 1. Class imbalance
ax1 = fig.add_subplot(gs[0, 0])
counts = df["isFraud"].value_counts()
colors = ["#2ecc71", "#e74c3c"]
bars = ax1.bar(["Legitimate", "Fraud"], counts.values, color=colors, edgecolor="white", linewidth=1.5)
ax1.set_title("Class Distribution", fontsize=14, fontweight="bold")
ax1.set_ylabel("Number of Transactions")
for bar, count in zip(bars, counts.values):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1000,
             f"{count:,}\n({count/len(df)*100:.1f}%)", ha="center", fontsize=11, fontweight="bold")
ax1.set_ylim(0, counts.max() * 1.15)

# 2. Transaction amount distribution
ax2 = fig.add_subplot(gs[0, 1])
legitimate = df[df["isFraud"]==0]["TransactionAmt"]
fraud = df[df["isFraud"]==1]["TransactionAmt"]
ax2.hist(np.log1p(legitimate), bins=50, alpha=0.6, color="#2ecc71", label=f"Legitimate (mean: ${legitimate.mean():.0f})")
ax2.hist(np.log1p(fraud), bins=50, alpha=0.6, color="#e74c3c", label=f"Fraud (mean: ${fraud.mean():.0f})")
ax2.set_title("Transaction Amount Distribution (log scale)", fontsize=14, fontweight="bold")
ax2.set_xlabel("Log(TransactionAmt + 1)")
ax2.set_ylabel("Frequency")
ax2.legend()

# 3. Fraud rate by hour
ax3 = fig.add_subplot(gs[1, 0])
df["hour"] = (df["TransactionDT"] / 3600 % 24).astype(int)
hourly = df.groupby("hour")["isFraud"].agg(["mean", "count"]).reset_index()
ax3.bar(hourly["hour"], hourly["mean"] * 100, color="#3498db", alpha=0.8, edgecolor="white")
ax3.set_title("Fraud Rate by Hour of Day", fontsize=14, fontweight="bold")
ax3.set_xlabel("Hour of Day")
ax3.set_ylabel("Fraud Rate (%)")
ax3.set_xticks(range(0, 24, 2))
ax3.axhline(y=df["isFraud"].mean()*100, color="red", linestyle="--", label=f"Overall avg: {df['isFraud'].mean()*100:.1f}%")
ax3.legend()

# 4. Fraud rate by day of week
ax4 = fig.add_subplot(gs[1, 1])
df["day"] = (df["TransactionDT"] / (3600*24) % 7).astype(int)
days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
daily = df.groupby("day")["isFraud"].mean() * 100
ax4.bar(days[:len(daily)], daily.values, color="#9b59b6", alpha=0.8, edgecolor="white")
ax4.set_title("Fraud Rate by Day of Week", fontsize=14, fontweight="bold")
ax4.set_xlabel("Day")
ax4.set_ylabel("Fraud Rate (%)")
ax4.axhline(y=df["isFraud"].mean()*100, color="red", linestyle="--", label="Overall avg")
ax4.legend()

# 5. Transaction amount by fraud
ax5 = fig.add_subplot(gs[2, 0])
data_to_plot = [np.log1p(legitimate.sample(5000)), np.log1p(fraud)]
bp = ax5.boxplot(data_to_plot, labels=["Legitimate", "Fraud"], patch_artist=True)
bp["boxes"][0].set_facecolor("#2ecc71")
bp["boxes"][1].set_facecolor("#e74c3c")
ax5.set_title("Transaction Amount Boxplot (log scale)", fontsize=14, fontweight="bold")
ax5.set_ylabel("Log(TransactionAmt + 1)")

# 6. Card type fraud rates
ax6 = fig.add_subplot(gs[2, 1])
card_fraud = df.groupby("card4")["isFraud"].agg(["mean", "count"]).reset_index()
card_fraud = card_fraud[card_fraud["count"] > 100].sort_values("mean", ascending=False)
colors_bar = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(card_fraud)))
bars = ax6.bar(card_fraud["card4"].astype(str), card_fraud["mean"]*100, color=colors_bar, edgecolor="white")
ax6.set_title("Fraud Rate by Card Type", fontsize=14, fontweight="bold")
ax6.set_xlabel("Card Type")
ax6.set_ylabel("Fraud Rate (%)")
ax6.tick_params(axis="x", rotation=30)
for bar, val in zip(bars, card_fraud["mean"]*100):
    ax6.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
             f"{val:.1f}%", ha="center", fontsize=10)

# 7. Top features correlation with fraud
ax7 = fig.add_subplot(gs[3, :])
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
correlations = df[num_cols].corr()["isFraud"].drop("isFraud").abs().sort_values(ascending=False).head(20)
colors_corr = ["#e74c3c" if c > 0.05 else "#3498db" for c in correlations.values]
ax7.barh(range(len(correlations)), correlations.values, color=colors_corr, edgecolor="white", alpha=0.85)
ax7.set_yticks(range(len(correlations)))
ax7.set_yticklabels(correlations.index, fontsize=10)
ax7.set_title("Top 20 Features Correlated with Fraud", fontsize=14, fontweight="bold")
ax7.set_xlabel("Absolute Correlation with isFraud")
ax7.axvline(x=0.05, color="red", linestyle="--", label="0.05 threshold")
ax7.legend()
ax7.invert_yaxis()

plt.savefig("src/reports/eda_report.png", dpi=150, bbox_inches="tight", facecolor="white")
print("EDA report saved to src/reports/eda_report.png")

# Print key stats
print("\n--- Key Findings ---")
print(f"Total transactions: {len(df):,}")
print(f"Fraud transactions: {df['isFraud'].sum():,} ({df['isFraud'].mean()*100:.2f}%)")
print(f"Avg legitimate amount: ${legitimate.mean():.2f}")
print(f"Avg fraud amount: ${fraud.mean():.2f}")
print(f"Peak fraud hour: {hourly.loc[hourly['mean'].idxmax(), 'hour']}:00")
print(f"Top correlated feature: {correlations.index[0]} ({correlations.iloc[0]:.4f})")