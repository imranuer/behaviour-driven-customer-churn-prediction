import pandas as pd

# =========================
# LOAD MONTHLY DATA
# =========================
df = pd.read_csv("product_monthly_trend.csv")

# sort properly
df = df.sort_values(by=["product_id", "year_month"])

# =========================
# CALCULATE CHANGE
# =========================
df['previous_sales'] = df.groupby('product_id')['monthly_sales'].shift(1)

# percentage change
df['sales_change'] = (df['monthly_sales'] - df['previous_sales']) / (df['previous_sales'] + 1)

# =========================
# CREATE LABEL
# =========================
def label_trend(x):
    if x > 0.05:
        return "increase"
    elif x < -0.05:
        return "decrease"
    else:
        return "maintain"

df['trend'] = df['sales_change'].apply(label_trend)

# =========================
# REMOVE FIRST ROW (no previous data)
# =========================
df = df.dropna(subset=['previous_sales'])

# =========================
# OUTPUT
# =========================
print(df.head())

df.to_csv("labeled_data.csv", index=False)

print("\n LABEL CREATED!")