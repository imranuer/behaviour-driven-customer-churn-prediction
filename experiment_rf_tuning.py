
import pandas as pd
import numpy as np

def build_monthly_behavior_dataset(
    products_path="products.csv",
    orders_path="orders.csv",
    order_items_path="order_items.csv",
    events_path="events.csv",
    output_path="experiment_monthly_behavior_dataset.csv"
):
    products = pd.read_csv(products_path)
    orders = pd.read_csv(orders_path)
    order_items = pd.read_csv(order_items_path)
    events = pd.read_csv(events_path)

    for df in [products, orders, order_items, events]:
        df.columns = df.columns.str.lower()

    products["category"] = products["category"].astype(str).str.lower().str.strip()
    products["brand"] = products["brand"].astype(str).str.lower().str.strip()

    orders["order_date"] = pd.to_datetime(orders["order_date"], errors="coerce")
    orders["order_month"] = orders["order_date"].dt.to_period("M")

    events["event_timestamp"] = pd.to_datetime(events["event_timestamp"], errors="coerce")
    events["event_month"] = events["event_timestamp"].dt.to_period("M")

    merged_orders = order_items.merge(
        orders,
        on=["order_id", "user_id"],
        how="left"
    )

    merged_orders = merged_orders.merge(
        products,
        on="product_id",
        how="left"
    )

    merged_orders["product_type"] = merged_orders["category"].astype(str).str.lower().str.strip()
    merged_orders["brand"] = merged_orders["brand"].astype(str).str.lower().str.strip()

    merged_orders["quantity"] = pd.to_numeric(
        merged_orders.get("quantity", 0),
        errors="coerce"
    ).fillna(0)

    if "item_total" in merged_orders.columns:
        merged_orders["amount_used"] = pd.to_numeric(
            merged_orders["item_total"],
            errors="coerce"
        ).fillna(0)
    elif "total_amount" in merged_orders.columns:
        merged_orders["amount_used"] = pd.to_numeric(
            merged_orders["total_amount"],
            errors="coerce"
        ).fillna(0)
    else:
        merged_orders["item_price"] = pd.to_numeric(
            merged_orders.get("item_price", 0),
            errors="coerce"
        ).fillna(0)
        merged_orders["amount_used"] = (
            merged_orders["quantity"] *
            merged_orders["item_price"]
        )

    events_full = events.merge(
        products,
        on="product_id",
        how="left"
    )

    events_full["product_type"] = events_full["category"].astype(str).str.lower().str.strip()
    events_full["brand"] = events_full["brand"].astype(str).str.lower().str.strip()
    events_full["event_type"] = events_full["event_type"].astype(str).str.lower().str.strip()

    all_months = sorted(
        merged_orders.loc[
            merged_orders["order_month"].dt.year == 2025,
            "order_month"
        ].dropna().unique()
    )

    if len(all_months) == 0:
        raise Exception("No 2025 monthly order data found.")

    product_brand_pairs = (
        products[["category", "brand"]]
        .drop_duplicates()
        .rename(columns={"category": "product_type"})
    )

    def safe_divide(a, b):
        return a / b if b != 0 else 0

    def get_event_count(df, event_name):
        if df.empty:
            return 0
        return int((df["event_type"] == event_name).sum())

    rows = []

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

        for current_month in all_months:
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

            if current_activity <= 0:
                continue

            total_orders = current_order_count

            total_spent = (
                current_orders["amount_used"].sum()
                if not current_orders.empty
                else 0
            )

            total_quantity = (
                current_orders["quantity"].sum()
                if not current_orders.empty
                else 0
            )

            avg_order_value = safe_divide(total_spent, total_orders)

            if not current_orders.empty:
                last_order_date = current_orders["order_date"].max()
                days_since_last_order = (
                    current_month.to_timestamp(how="end") -
                    last_order_date
                ).days
            else:
                days_since_last_order = 31

            view_count = get_event_count(current_events, "view")
            cart_count = get_event_count(current_events, "cart")
            purchase_count = current_purchase_event_count
            wishlist_count = get_event_count(current_events, "wishlist")

            total_events = (
                view_count +
                cart_count +
                purchase_count +
                wishlist_count
            )

            conversion_rate = safe_divide(purchase_count, view_count)

            if cart_count > 0:
                cart_abandon_rate = safe_divide(
                    cart_count - purchase_count,
                    cart_count
                )
                cart_abandon_rate = max(cart_abandon_rate, 0)
            else:
                cart_abandon_rate = 0

            for forecast_month in [1, 2, 3]:
                future_start = current_month + 1
                future_end = current_month + forecast_month

                if future_end > max(all_months):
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

                # Real future-month label:
                # churn = 1 when actual future average activity is lower
                # than current month activity.
                churn = 1 if future_activity_average < current_activity else 0

                retention_ratio = min(
                    safe_divide(future_activity_average, current_activity),
                    1
                )

                actual_churn_percentage = 1 - retention_ratio

                rows.append({
                    "current_month": str(current_month),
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
                    "actual_churn_percentage": actual_churn_percentage,
                    "churn": churn
                })

    dataset = pd.DataFrame(rows)

    if dataset.empty:
        raise Exception("Monthly behaviour training dataset is empty.")

    dataset.to_csv(output_path, index=False)
    return dataset


import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

OUTPUT_DIR = "experiment_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

dataset = build_monthly_behavior_dataset(
    output_path=os.path.join(OUTPUT_DIR, "experiment_monthly_behavior_dataset.csv")
)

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

X = pd.get_dummies(dataset[feature_cols], drop_first=True).fillna(0)
y = dataset["churn"].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


def get_metrics(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp
    }


results = []
experiment_no = 1

# Experiment 1-4: change n_estimators
for n_estimators in [100, 150, 200, 250]:

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=10,
        min_samples_split=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    row = {
        "experiment": experiment_no,
        "model": "Random Forest",
        "phase": "n_estimators",
        "n_estimators": n_estimators,
        "max_depth": 10,
        "min_samples_split": 5
    }

    row.update(get_metrics(y_test, y_pred))
    results.append(row)

    print(
        f"RF Exp {experiment_no}: "
        f"n={n_estimators}, depth=10, split=5, "
        f"accuracy={row['accuracy']:.4f}"
    )

    experiment_no += 1


# Experiment 5-8: change max_depth
depth_results = []

for max_depth in [8, 10, 12, 15]:

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=max_depth,
        min_samples_split=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    row = {
        "experiment": experiment_no,
        "model": "Random Forest",
        "phase": "max_depth",
        "n_estimators": 200,
        "max_depth": max_depth,
        "min_samples_split": 5
    }

    row.update(get_metrics(y_test, y_pred))
    results.append(row)
    depth_results.append(row)

    print(
        f"RF Exp {experiment_no}: "
        f"n=200, depth={max_depth}, split=5, "
        f"accuracy={row['accuracy']:.4f}"
    )

    experiment_no += 1


# Pick best max_depth from Experiment 5-8
depth_results_df = pd.DataFrame(depth_results)

best_depth = (
    depth_results_df
    .sort_values(by=["accuracy", "f1_score"], ascending=False)
    .iloc[0]["max_depth"]
)

best_depth = int(best_depth)

print("\nBest max_depth from Experiment 5-8:", best_depth)


# Experiment 9-12: use best max_depth, change min_samples_split
for min_samples_split in [2, 3, 4, 5]:

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=best_depth,
        min_samples_split=min_samples_split,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    row = {
        "experiment": experiment_no,
        "model": "Random Forest",
        "phase": "min_samples_split",
        "n_estimators": 200,
        "max_depth": best_depth,
        "min_samples_split": min_samples_split
    }

    row.update(get_metrics(y_test, y_pred))
    results.append(row)

    print(
        f"RF Exp {experiment_no}: "
        f"n=200, depth={best_depth}, split={min_samples_split}, "
        f"accuracy={row['accuracy']:.4f}"
    )

    experiment_no += 1


results_df = pd.DataFrame(results)

results_path = os.path.join(OUTPUT_DIR, "rf_hyperparameter_results.csv")
results_df.to_csv(results_path, index=False)

best_result = results_df.sort_values(
    by=["accuracy", "f1_score"],
    ascending=False
).head(1)

best_path = os.path.join(OUTPUT_DIR, "best_rf_result.csv")
best_result.to_csv(best_path, index=False)

print("\nRandom Forest tuning completed.")
print("Results saved:", results_path)
print("\nBest Random Forest result:")
print(best_result)
