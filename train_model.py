import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score
from sklearn.utils.class_weight import compute_class_weight

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical

# =========================================================
# 1. LOAD DATA
# =========================================================
df = pd.read_csv("clean_dataset.csv")
print("Dataset loaded:", df.shape)

df["forecast_month"] = np.random.choice([1, 2, 3], size=len(df))

print("Forecast month column added")

# =========================================================
# 2. CHECK TARGET
# =========================================================
if "churn" not in df.columns:
    raise Exception("❌ churn column not found!")

# =========================================================
# 3. SPLIT FEATURES / TARGET
# =========================================================
y = df["churn"]
X = df[["product_type", "brand", "forecast_month"]]

# =========================================================
# 4. DROP ID COLUMNS (VERY IMPORTANT)
# =========================================================
X = X[[col for col in X.columns if "id" not in col.lower()]]

# =========================================================
# 5. DROP DATETIME COLUMNS
# =========================================================
X = X[[col for col in X.columns if not any(x in col.lower() for x in ["time", "date"])]]

# =========================================================
# 6. HANDLE CATEGORICAL DATA (BEST METHOD)
# =========================================================
X = pd.get_dummies(X, drop_first=True)

joblib.dump(X.columns.tolist(), "features.pkl")

print("Feature columns saved")

print("After encoding shape:", X.shape)

# =========================================================
# 7. FINAL SAFETY CHECK (NO STRING LEFT)
# =========================================================
if len(X.select_dtypes(include=['object']).columns) > 0:
    raise Exception("❌ Still contains non-numeric columns!")

# =========================================================
# 8. TRAIN TEST SPLIT
# =========================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =========================================================
# 9. SCALING
# =========================================================
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# =========================================================
# 10. HANDLE IMBALANCE
# =========================================================
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_train),
    y=y_train
)

class_weights = dict(enumerate(class_weights))
print("Class weights:", class_weights)

# =========================================================
# 11. PREPARE TARGET FOR ANN
# =========================================================
num_classes = len(np.unique(y))

y_train_cat = to_categorical(y_train, num_classes)
y_test_cat = to_categorical(y_test, num_classes)

# =========================================================
# 12. BUILD MODEL
# =========================================================
model = Sequential()

model.add(Dense(64, activation="relu", input_dim=X_train.shape[1]))
model.add(Dense(32, activation="relu"))
model.add(Dense(num_classes, activation="softmax"))

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# =========================================================
# 13. TRAIN
# =========================================================
history = model.fit(
    X_train, y_train_cat,
    epochs=20,
    batch_size=32,
    validation_split=0.2,
    class_weight=class_weights,
    verbose=1
)

# =========================================================
# 14. EVALUATE
# =========================================================
y_pred = model.predict(X_test)
# Get probability of churn (class 1)
y_pred_prob = y_pred[:, 1]

# Adjust threshold (IMPORTANT)
threshold = 0.6   # try 0.6–0.8

y_pred_classes = (y_pred_prob > threshold).astype(int)

print("\nAccuracy:", accuracy_score(y_test, y_pred_classes))

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred_classes))

# =========================================================
# SAVE MODEL + SCALER (FINAL STEP)
# =========================================================
joblib.dump(scaler, "scaler.pkl")
model.save("ann_model.h5")

print("Model, scaler, and features saved successfully")

