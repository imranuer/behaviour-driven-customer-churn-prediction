import pandas as pd

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("final_data.csv")

# convert datetime
df['order_date'] = pd.to_datetime(df['order_date'], errors='coerce')
df['event_timestamp'] = pd.to_datetime(df['event_timestamp'], errors='coerce')

# =========================
# 1. PURCHASE FEATURES
# =========================
purchase = df.groupby('user_id').agg(
    total_orders=('order_id_x', 'nunique'),
    total_spent=('total_amount', 'sum'),
    avg_order_value=('total_amount', 'mean'),
    total_quantity=('quantity', 'sum')
).reset_index()

# =========================
# 2. RECENCY (VERY IMPORTANT)
# =========================
latest_date = df['order_date'].max()

recency = df.groupby('user_id').agg(
    last_order=('order_date', 'max')
).reset_index()

recency['days_since_last_order'] = (latest_date - recency['last_order']).dt.days

# =========================
# 3. EVENT FEATURES (VERY IMPORTANT)
# =========================
events = df.groupby(['user_id', 'event_type']).size().unstack(fill_value=0).reset_index()

# total engagement
events['total_events'] = events.drop(columns=['user_id']).sum(axis=1)

# =========================
# 4. CONVERSION FEATURE (ADVANCED 🔥)
# =========================
# example: how many views vs purchases
if 'view' in events.columns:
    events['view_count'] = events['view']
else:
    events['view_count'] = 0

events['conversion_rate'] = purchase['total_orders'] / (events['view_count'] + 1)

# =========================
# 5. MERGE ALL FEATURES
# =========================
features = purchase.merge(recency[['user_id','days_since_last_order']], on='user_id', how='left')
features = features.merge(events, on='user_id', how='left')

# =========================
# 6. FINAL CLEAN
# =========================
features.fillna(0, inplace=True)

# =========================
# OUTPUT
# =========================
print("\n===== FEATURES =====")
print(features.head())
print("\nShape:", features.shape)

features.to_csv("features_data.csv", index=False)

print("\n FEATURE ENGINEERING DONE!")