import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping


# =========================================================
# 1. LOAD RAW DATASETS
# =========================================================
products_df = pd.read_csv("products.csv")
orders_df = pd.read_csv("orders.csv")
order_items_df = pd.read_csv("order_items.csv")
events_df = pd.read_csv("events.csv")

products_df.columns = products_df.columns.str.lower()
orders_df.columns = orders_df.columns.str.lower()
order_items_df.columns = order_items_df.columns.str.lower()
events_df.columns = events_df.columns.str.lower()

products_df["category"] = products_df["category"].astype(str).str.lower().str.strip()
products_df["brand"] = products_df["brand"].astype(str).str.lower().str.strip()

print("Products:", products_df.shape)
print("Orders:", orders_df.shape)
print("Order Items:", order_items_df.shape)
print("Events:", events_df.shape)


# =========================================================
# 2. MERGE ORDERS + ORDER ITEMS + PRODUCTS
# =========================================================
merged_orders = pd.merge(
    order_items_df,
    orders_df,
    on="order_id",
    how="left"
)

merged_orders = pd.merge(
    merged_orders,
    products_df,
    on="product_id",
    how="left"
)

merged_orders["product_type"] = merged_orders["category"].astype(str).str.lower().str.strip()
merged_orders["brand"] = merged_orders["brand"].astype(str).str.lower().str.strip()

if "quantity" in merged_orders.columns:
    merged_orders["quantity"] = pd.to_numeric(
        merged_orders["quantity"],
        errors="coerce"
    ).fillna(0)
else:
    merged_orders["quantity"] = 0

if "price" in merged_orders.columns:
    merged_orders["price"] = pd.to_numeric(
        merged_orders["price"],
        errors="coerce"
    ).fillna(0)
else:
    merged_orders["price"] = 0

# Keep this close to your Flask app behaviour.
# Your app currently uses total_amount after merging.
if "total_amount" in merged_orders.columns:
    merged_orders["amount_used"] = pd.to_numeric(
        merged_orders["total_amount"],
        errors="coerce"
    ).fillna(0)
elif "item_total" in merged_orders.columns:
    merged_orders["amount_used"] = pd.to_numeric(
        merged_orders["item_total"],
        errors="coerce"
    ).fillna(0)
else:
    merged_orders["amount_used"] = merged_orders["quantity"] * merged_orders["price"]

if "order_date" not in merged_orders.columns:
    raise Exception("order_date column not found in orders.csv.")

merged_orders["order_date"] = pd.to_datetime(
    merged_orders["order_date"],
    errors="coerce"
)

merged_orders = merged_orders.dropna(subset=["order_date"])
merged_orders["order_month"] = merged_orders["order_date"].dt.to_period("M")


# =========================================================
# 3. MERGE EVENTS + PRODUCTS
# =========================================================
events_full = pd.merge(
    events_df,
    products_df,
    on="product_id",
    how="left"
)

events_full["product_type"] = events_full["category"].astype(str).str.lower().str.strip()
events_full["brand"] = events_full["brand"].astype(str).str.lower().str.strip()

if "event_type" in events_full.columns:
    events_full["event_type"] = events_full["event_type"].astype(str).str.lower().str.strip()
else:
    events_full["event_type"] = "unknown"

if "event_timestamp" not in events_full.columns:
    raise Exception("event_timestamp column not found in events.csv.")

events_full["event_timestamp"] = pd.to_datetime(
    events_full["event_timestamp"],
    errors="coerce"
)

events_full = events_full.dropna(subset=["event_timestamp"])
events_full["event_month"] = events_full["event_timestamp"].dt.to_period("M")


# =========================================================
# 4. MONTH INFORMATION
# =========================================================
all_months = sorted(merged_orders["order_month"].dropna().unique())

if len(all_months) == 0:
    raise Exception("No valid monthly order data found.")

min_month = min(all_months)
max_month = max(all_months)

print("\nAvailable order month range:")
print("From:", min_month)
print("To:", max_month)


# =========================================================
# 5. PRODUCT-BRAND PAIRS
# =========================================================
product_brand_pairs = (
    products_df[["category", "brand"]]
    .drop_duplicates()
    .rename(columns={"category": "product_type"})
)

print("\nProduct-brand pairs:", product_brand_pairs.shape)


# =========================================================
# 6. HELPER FUNCTIONS
# =========================================================
def safe_divide(a, b):
    return a / b if b != 0 else 0


def month_end_date(period_value):
    return period_value.to_timestamp(how="end")


def get_event_count(df, event_name):
    if df.empty:
        return 0

    return len(
        df[
            df["event_type"].astype(str).str.lower().str.strip()
            == event_name
        ]
    )


# =========================================================
# 7. CREATE MONTHLY FORECAST TRAINING DATA
# =========================================================
training_rows = []

for _, pair in product_brand_pairs.iterrows():

    product_type = pair["product_type"]
    brand = pair["brand"]

    product_orders = merged_orders[
        (merged_orders["product_type"] == product_type) &
        (merged_orders["brand"] == brand)
    ]

    product_events = events_full[
        (events_full["product_type"] == product_type) &
        (events_full["brand"] == brand)
    ]

    if product_orders.empty and product_events.empty:
        continue

    for current_month in all_months:

        # Historical/current behaviour available up to current month
        history_orders = product_orders[
            product_orders["order_month"] <= current_month
        ]

        history_events = product_events[
            product_events["event_month"] <= current_month
        ]

        if history_orders.empty and history_events.empty:
            continue

        # Current month activity only
        current_orders = product_orders[
            product_orders["order_month"] == current_month
        ]

        current_events = product_events[
            product_events["event_month"] == current_month
        ]

        current_order_count = (
            current_orders["order_id"].nunique()
            if not current_orders.empty
            else 0
        )

        current_purchase_event_count = get_event_count(
            current_events,
            "purchase"
        )

        current_activity = (
            current_order_count +
            current_purchase_event_count
        )

        # Skip rows with no current activity because there is no meaningful
        # base activity to compare against future months.
        if current_activity <= 0:
            continue

        total_orders = (
            history_orders["order_id"].nunique()
            if not history_orders.empty
            else 0
        )

        total_spent = (
            history_orders["amount_used"].sum()
            if not history_orders.empty
            else 0
        )

        total_quantity = (
            history_orders["quantity"].sum()
            if not history_orders.empty
            else 0
        )

        avg_order_value = safe_divide(total_spent, total_orders)

        if not history_orders.empty:
            last_order_date = history_orders["order_date"].max()
            days_since_last_order = (
                month_end_date(current_month) - last_order_date
            ).days
        else:
            days_since_last_order = 0

        view_count = get_event_count(history_events, "view")
        cart_count = get_event_count(history_events, "cart")
        purchase_count = get_event_count(history_events, "purchase")
        wishlist_count = get_event_count(history_events, "wishlist")

        total_events = (
            view_count +
            cart_count +
            purchase_count +
            wishlist_count
        )

        conversion_rate = safe_divide(purchase_count, view_count)

        if cart_count > 0:
            cart_abandon_rate = (cart_count - purchase_count) / cart_count
            cart_abandon_rate = max(cart_abandon_rate, 0)
        else:
            cart_abandon_rate = 0

        for forecast_month in [1, 2, 3]:

            future_start = current_month + 1
            future_end = current_month + forecast_month

            # Only keep rows where the future period exists in the dataset.
            # Example: if current month is November, 3-month forecast cannot be known.
            if future_end > max_month:
                continue

            future_orders = product_orders[
                (product_orders["order_month"] >= future_start) &
                (product_orders["order_month"] <= future_end)
            ]

            future_events = product_events[
                (product_events["event_month"] >= future_start) &
                (product_events["event_month"] <= future_end)
            ]

            future_order_count = (
                future_orders["order_id"].nunique()
                if not future_orders.empty
                else 0
            )

            future_purchase_event_count = get_event_count(
                future_events,
                "purchase"
            )

            future_activity_total = (
                future_order_count +
                future_purchase_event_count
            )

            future_activity_average = safe_divide(
                future_activity_total,
                forecast_month
            )

            # =====================================================
            # REAL FORECAST LABEL FROM FUTURE MONTH DATA
            # =====================================================
            # Churn probability is based on the drop between current
            # activity and average future activity.
            #
            # If future activity is the same or higher, churn = low.
            # If future activity drops strongly, churn = high.
            retention_ratio = safe_divide(
                future_activity_average,
                current_activity
            )

            retention_ratio = min(retention_ratio, 1)

            churn_probability = 1 - retention_ratio

            # Prevent exact 0 or exact 1 because ANN trains better
            # with practical probability values.
            churn_probability = min(
                max(churn_probability, 0.01),
                0.99
            )

            churn = 1 if churn_probability >= 0.50 else 0

            training_rows.append({
                "current_month": current_month,

                "product_type": product_type,
                "brand": brand,
                "forecast_month": forecast_month,

                "total_orders": total_orders,
                "total_spent": total_spent,
                "avg_order_value": avg_order_value,
                "total_quantity": total_quantity,
                "days_since_last_order": days_since_last_order,

                "view": view_count,
                "cart": cart_count,
                "purchase": purchase_count,
                "wishlist": wishlist_count,

                "view_count": view_count,
                "total_events": total_events,
                "conversion_rate": conversion_rate,
                "cart_abandon_rate": cart_abandon_rate,

                "current_activity": current_activity,
                "future_activity_average": future_activity_average,
                "churn_probability": churn_probability,
                "churn": churn
            })


model_df = pd.DataFrame(training_rows)

print("\nTraining data created:", model_df.shape)

if model_df.empty:
    raise Exception("Training dataset is empty. Check monthly training data logic.")

print("\nFinal class distribution:")
print(model_df["churn"].value_counts())

print("\nChurn probability range:")
print(model_df["churn_probability"].describe())

model_df.to_csv("ann_monthly_training_dataset.csv", index=False)
print("\nTraining dataset saved: ann_monthly_training_dataset.csv")


# =========================================================
# 8. FEATURE SELECTION
# =========================================================
feature_cols = [
    "product_type",
    "brand",
    "forecast_month",

    "total_orders",
    "total_spent",
    "avg_order_value",
    "total_quantity",
    "days_since_last_order",

    "view",
    "cart",
    "purchase",
    "wishlist",

    "view_count",
    "total_events",
    "conversion_rate",
    "cart_abandon_rate"
]

X_all = model_df[feature_cols]
y_prob_all = model_df["churn_probability"]
y_class_all = model_df["churn"]

X_all = pd.get_dummies(X_all, drop_first=True)
X_all = X_all.fillna(0)

joblib.dump(X_all.columns.tolist(), "ann_behavior_features.pkl")

if y_class_all.nunique() < 2:
    raise ValueError(
        "Training failed: churn class has only one class. "
        "Check the future-month churn label generation."
    )

print("\nNumber of model features:", len(X_all.columns))


# =========================================================
# 9. TIME-BASED TRAIN TEST SPLIT
# =========================================================
unique_months = sorted(model_df["current_month"].unique())

if len(unique_months) < 4:
    raise Exception(
        "Not enough monthly data for time-based split. "
        "At least 4 months are recommended."
    )

split_index = int(len(unique_months) * 0.80)

if split_index >= len(unique_months):
    split_index = len(unique_months) - 1

train_months = unique_months[:split_index]
test_months = unique_months[split_index:]

train_df = model_df[model_df["current_month"].isin(train_months)]
test_df = model_df[model_df["current_month"].isin(test_months)]

if train_df.empty or test_df.empty:
    raise Exception("Time-based train/test split failed.")

print("\nTime-based split:")
print("Training months:", train_months[0], "to", train_months[-1])
print("Testing months:", test_months[0], "to", test_months[-1])
print("Train rows:", train_df.shape[0])
print("Test rows:", test_df.shape[0])

print("\nTrain class distribution:")
print(train_df["churn"].value_counts())

print("\nTest class distribution:")
print(test_df["churn"].value_counts())


# =========================================================
# 10. TIME-BASED VALIDATION SPLIT
# =========================================================
train_unique_months = sorted(train_df["current_month"].unique())

if len(train_unique_months) >= 4:
    val_index = int(len(train_unique_months) * 0.80)

    if val_index >= len(train_unique_months):
        val_index = len(train_unique_months) - 1

    model_train_months = train_unique_months[:val_index]
    val_months = train_unique_months[val_index:]

    train_main_df = train_df[
        train_df["current_month"].isin(model_train_months)
    ]

    val_df = train_df[
        train_df["current_month"].isin(val_months)
    ]

else:
    stratify_value = (
        train_df["churn"]
        if train_df["churn"].nunique() == 2
        else None
    )

    train_main_df, val_df = train_test_split(
        train_df,
        test_size=0.20,
        random_state=42,
        stratify=stratify_value
    )

print("\nValidation split:")
print("Train-main rows:", train_main_df.shape[0])
print("Validation rows:", val_df.shape[0])


# =========================================================
# 11. PREPARE ARRAYS
# =========================================================
X_train = X_all.loc[train_main_df.index]
X_val = X_all.loc[val_df.index]
X_test = X_all.loc[test_df.index]

y_prob_train = y_prob_all.loc[train_main_df.index]
y_prob_val = y_prob_all.loc[val_df.index]
y_prob_test = y_prob_all.loc[test_df.index]

y_class_test = y_class_all.loc[test_df.index]


# =========================================================
# 12. SCALING
# =========================================================
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

joblib.dump(scaler, "ann_behavior_scaler.pkl")


# =========================================================
# 13. BUILD ANN MODEL
# =========================================================
model = Sequential([
    Input(shape=(X_train_scaled.shape[1],)),

    Dense(32, activation="relu"),
    Dropout(0.20),

    Dense(16, activation="relu"),
    Dropout(0.10),

    Dense(8, activation="relu"),

    Dense(1, activation="sigmoid")
])

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss="binary_crossentropy",
    metrics=["mae"]
)


# =========================================================
# 14. TRAIN ANN MODEL
# =========================================================
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=8,
    restore_best_weights=True
)

history = model.fit(
    X_train_scaled,
    y_prob_train,
    validation_data=(X_val_scaled, y_prob_val),
    epochs=80,
    batch_size=8,
    callbacks=[early_stop],
    verbose=1
)


# =========================================================
# 15. EVALUATION ON LATER MONTHS
# =========================================================
y_pred_prob = model.predict(X_test_scaled).flatten()
y_pred_class = (y_pred_prob >= 0.50).astype(int)

accuracy = accuracy_score(y_class_test, y_pred_class)

print("\nTime-Based Test Accuracy:", accuracy)

print("\nClassification Report:")
print(
    classification_report(
        y_class_test,
        y_pred_class,
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_class_test, y_pred_class))

print("\nPredicted probability range on later months:")
print(pd.Series(y_pred_prob).describe())


# =========================================================
# 16. SAVE MODEL
# =========================================================
model.save("ann_behavior_model.h5")

print("\nANN behaviour model saved: ann_behavior_model.h5")
print("ANN scaler saved: ann_behavior_scaler.pkl")
print("ANN features saved: ann_behavior_features.pkl")