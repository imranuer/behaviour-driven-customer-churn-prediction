import pandas as pd
import numpy as np

# =========================================================
# 1. LOAD DATASETS
# =========================================================
orders = pd.read_csv("orders.csv")
order_items = pd.read_csv("order_items.csv")
events = pd.read_csv("events.csv")
products = pd.read_csv("products.csv")

print("\nDatasets loaded successfully")

# =========================================================
# 2. STANDARDISE COLUMN NAMES
# =========================================================
orders.columns = orders.columns.str.lower()
order_items.columns = order_items.columns.str.lower()
events.columns = events.columns.str.lower()
products.columns = products.columns.str.lower()

# =========================================================
# 3. MERGE ORDERS + ORDER ITEMS
# =========================================================
full_data = pd.merge(
    orders,
    order_items,
    on="order_id",
    how="inner",
    suffixes=("", "_dup")
)

# =========================================================
# 4. REMOVE DUPLICATE COLUMNS
# =========================================================
dup_cols = [col for col in full_data.columns if "_dup" in col]
full_data.drop(columns=dup_cols, inplace=True, errors="ignore")

# =========================================================
# 5. FIX product_id
# =========================================================
if "product_id_x" in full_data.columns:
    full_data.rename(columns={"product_id_x": "product_id"}, inplace=True)

if "product_id_y" in full_data.columns:
    full_data.drop(columns=["product_id_y"], inplace=True)

# =========================================================
# 6. MERGE PRODUCTS
# =========================================================
if "product_id" in full_data.columns:
    full_data = pd.merge(full_data, products, on="product_id", how="left")
    print("Products merged successfully")
else:
    print("ERROR: product_id not found")

# =========================================================
# 7. MERGE EVENTS (USE user_id)
# =========================================================
if "user_id" in full_data.columns and "user_id" in events.columns:
    full_data = pd.merge(
        full_data,
        events,
        on="user_id",
        how="left",
        suffixes=("", "_event")
    )
    print("Events merged successfully")

# =========================================================
# 8. FEATURE ENGINEERING
# =========================================================
full_data["price"] = pd.to_numeric(full_data.get("price", 0), errors="coerce").fillna(0)
full_data["quantity"] = pd.to_numeric(full_data.get("quantity", 0), errors="coerce").fillna(0)

full_data["total_spent"] = full_data["price"] * full_data["quantity"]

# =========================================================
# 9. PRODUCT TYPE
# =========================================================
if "category" in full_data.columns:
    full_data["product_type"] = full_data["category"].str.lower().str.strip()
    print("product_type created")

# =========================================================
# 10. HANDLE MISSING VALUES
# =========================================================
for col in full_data.columns:
    if full_data[col].dtype == "object":
        full_data[col] = full_data[col].fillna("unknown")
    else:
        full_data[col] = full_data[col].fillna(0)

# =========================================================
# 11. CREATE CHURN (FIXED VERSION)
# =========================================================

# Aggregate user behaviour
user_summary = full_data.groupby("user_id").agg({
    "quantity": "sum",
    "total_spent": "sum"
}).reset_index()

# 🔥 BETTER CHURN DEFINITION (BALANCED)
user_summary["churn"] = (
    (user_summary["quantity"] <= 3) |
    (user_summary["total_spent"] < 300)
).astype(int)

# Merge back
full_data = pd.merge(
    full_data,
    user_summary[["user_id", "churn"]],
    on="user_id",
    how="left"
)

print("Churn column created successfully")

# =========================================================
# 12. DEBUG CHECK
# =========================================================
print("\nCHURN DISTRIBUTION:")
print(full_data["churn"].value_counts())

print("\nFINAL DATA INFO:")
print(full_data.info())

print("\nSAMPLE DATA:")
print(full_data.head())

# =========================================================
# 13. SAVE FINAL DATA
# =========================================================
full_data.to_csv("clean_dataset.csv", index=False)

print("\nCLEAN DATA SAVED → clean_dataset.csv")