import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


# =========================================================
# 1. LOAD BEHAVIOUR DATASET
# =========================================================
df = pd.read_csv("features_data.csv")
clean_data = pd.read_csv("clean_dataset.csv")

# Add churn label to features_data
user_churn = clean_data.groupby("user_id")["churn"].max().reset_index()
df = df.merge(user_churn, on="user_id", how="inner")

print("Dataset shape:", df.shape)
print("\nChurn distribution:")
print(df["churn"].value_counts())


# =========================================================
# 2. SELECT ONLY BEHAVIOURAL FEATURES
# =========================================================
selected_features = [
    "total_orders",
    "total_spent",
    "avg_order_value",
    "total_quantity",
    "days_since_last_order",
    "view_count",
    "conversion_rate",
    "total_events"
]

# Add optional columns if they exist
for col in ["view", "cart", "purchase", "wishlist"]:
    if col in df.columns:
        selected_features.append(col)

X = df[selected_features].fillna(0)
y = df["churn"]

print("\nSelected features:")
print(selected_features)


# =========================================================
# 3. TRAIN TEST SPLIT
# =========================================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# =========================================================
# 4. EXPERIMENT 1: n_estimators
# =========================================================
n_results = []

print("\n=== Experiment 1: n_estimators ===")

for n in [50, 100, 150, 200, 250, 300]:
    model = RandomForestClassifier(
        n_estimators=n,
        max_depth=12,
        min_samples_split=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    n_results.append({
        "parameter": "n_estimators",
        "value": n,
        "accuracy": acc
    })

    print(f"n_estimators={n} | Accuracy={acc:.4f}")


# =========================================================
# 5. EXPERIMENT 2: max_depth
# =========================================================
depth_results = []

print("\n=== Experiment 2: max_depth ===")

for depth in [5, 8, 10, 12, 15, None]:
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=depth,
        min_samples_split=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    depth_results.append({
        "parameter": "max_depth",
        "value": str(depth),
        "accuracy": acc
    })

    print(f"max_depth={depth} | Accuracy={acc:.4f}")


# =========================================================
# 6. EXPERIMENT 3: min_samples_split
# =========================================================
split_results = []

print("\n=== Experiment 3: min_samples_split ===")

for split in [2, 5, 10, 20]:
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_split=split,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    split_results.append({
        "parameter": "min_samples_split",
        "value": split,
        "accuracy": acc
    })

    print(f"min_samples_split={split} | Accuracy={acc:.4f}")


# =========================================================
# 7. SAVE RESULTS
# =========================================================
results = pd.DataFrame(n_results + depth_results + split_results)
results.to_csv("rf_hyperparameter_tuning_results.csv", index=False)

print("\nHyperparameter tuning completed.")
print("Results saved as rf_hyperparameter_tuning_results.csv")