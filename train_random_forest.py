import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.ensemble import RandomForestClassifier


# =========================================================
# 1. LOAD DATASET
# =========================================================
df = pd.read_csv("clean_dataset.csv")

print("Dataset loaded successfully:", df.shape)


# =========================================================
# 2. CHECK TARGET COLUMN
# =========================================================
if "churn" not in df.columns:
    raise Exception("churn column not found in dataset!")

print("\nChurn distribution:")
print(df["churn"].value_counts())


# =========================================================
# 3. SPLIT FEATURES AND TARGET
# =========================================================
y = df["churn"]
X = df.drop(columns=["churn"])


# =========================================================
# 4. REMOVE UNNECESSARY COLUMNS
# =========================================================
# Remove ID columns
X = X[[col for col in X.columns if "id" not in col.lower()]]

# Remove date/time columns
X = X[[col for col in X.columns if not any(word in col.lower() for word in ["date", "time"])]]

print("\nFeatures after removing ID and date columns:")
print(X.columns.tolist())


# =========================================================
# 5. HANDLE MISSING VALUES
# =========================================================
for col in X.columns:
    if X[col].dtype == "object":
        X[col] = X[col].fillna("unknown")
    else:
        X[col] = X[col].fillna(0)


# =========================================================
# 6. ENCODE CATEGORICAL FEATURES
# =========================================================
X = pd.get_dummies(X, drop_first=True)

print("\nAfter encoding:", X.shape)


# =========================================================
# 7. SAVE FEATURE COLUMNS
# =========================================================
feature_columns = X.columns.tolist()
joblib.dump(feature_columns, "rf_features.pkl")

print("Feature columns saved as rf_features.pkl")


# =========================================================
# 8. TRAIN TEST SPLIT
# =========================================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining data:", X_train.shape)
print("Testing data:", X_test.shape)


# =========================================================
# 9. BUILD RANDOM FOREST MODEL
# =========================================================
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=12,
    min_samples_split=5,
    class_weight="balanced",
    random_state=42
)


# =========================================================
# 10. TRAIN MODEL
# =========================================================
model.fit(X_train, y_train)

print("\nRandom Forest model training completed.")


# =========================================================
# 11. MODEL EVALUATION
# =========================================================
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# =========================================================
# 12. FEATURE IMPORTANCE
# =========================================================
importance_df = pd.DataFrame({
    "feature": X.columns,
    "importance": model.feature_importances_
}).sort_values(by="importance", ascending=False)

print("\nTop 10 Important Features:")
print(importance_df.head(10))

importance_df.to_csv("rf_feature_importance.csv", index=False)

print("\nFeature importance saved as rf_feature_importance.csv")


# =========================================================
# 13. SAVE RANDOM FOREST MODEL
# =========================================================
joblib.dump(model, "random_forest_model.pkl")

print("\nRandom Forest model saved as random_forest_model.pkl")
print("Training process completed successfully.")