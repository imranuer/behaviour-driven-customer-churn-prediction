import pandas as pd

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("final_data.csv")
products = pd.read_csv("products.csv")  # 🔥 ADD PRODUCT TABLE

# =========================
# FIX COLUMN NAMES
# =========================
if 'product_id_x' in df.columns:
    df.rename(columns={'product_id_x': 'product_id'}, inplace=True)

if 'order_id_x' in df.columns:
    df.rename(columns={'order_id_x': 'order_id'}, inplace=True)

# =========================
# CLEAN PRODUCTS (GET NAME)
# =========================
products = products[['product_id', 'product_name']]
products.drop_duplicates(inplace=True)

# =========================
# CONVERT DATE (IMPORTANT FOR TIME ANALYSIS)
# =========================
df['order_date'] = pd.to_datetime(df['order_date'], errors='coerce')

# =========================
# 1. PURCHASE FEATURES
# =========================
purchase = df.groupby('product_id').agg(
    total_purchased=('order_id', 'count'),
    total_revenue=('total_amount', 'sum'),
    avg_price=('price', 'mean')
).reset_index()

# =========================
# 2. EVENT FEATURES
# =========================
events = df.groupby(['product_id', 'event_type']).size().unstack(fill_value=0).reset_index()

# Ensure columns exist
for col in ['view', 'cart', 'purchase']:
    if col not in events.columns:
        events[col] = 0

# =========================
# 3. COMBINE FEATURES
# =========================
features = purchase.merge(events, on='product_id', how='left')

# 🔥 ADD PRODUCT NAME
features = features.merge(products, on='product_id', how='left')

# =========================
# 4. ADVANCED FEATURES
# =========================
features['conversion_rate'] = features['total_purchased'] / (features['view'] + 1)

features['cart_abandon_rate'] = (
    (features['cart'] - features['total_purchased']) / (features['cart'] + 1)
)

features['engagement_score'] = features['view'] + features['cart']

# =========================
# 5. FINAL CLEAN
# =========================
features.fillna(0, inplace=True)

# =========================
# SAVE PRODUCT FEATURES
# =========================
print("\n===== PRODUCT FEATURES =====")
print(features.head())

print("\nShape:", features.shape)

features.to_csv("product_features.csv", index=False)

print("\n✅ PRODUCT FEATURE ENGINEERING DONE!")

# =====================================================
# 🔥 6. MONTHLY TREND (VERY IMPORTANT FOR YOUR SYSTEM)
# =====================================================
df['year_month'] = df['order_date'].dt.to_period('M')

monthly = df.groupby(['product_id', 'year_month']).agg(
    monthly_sales=('order_id', 'count')
).reset_index()

# convert period to string
monthly['year_month'] = monthly['year_month'].astype(str)

# 🔥 ADD PRODUCT NAME TO MONTHLY DATA
monthly = monthly.merge(products, on='product_id', how='left')

# =========================
# SAVE MONTHLY DATA
# =========================
print("\n===== MONTHLY TREND =====")
print(monthly.head())

monthly.to_csv("product_monthly_trend.csv", index=False)

print("\n MONTHLY TREND DATA CREATED!")