import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("labeled_data.csv")

print("\n===== ORIGINAL DATA =====")
print(df.head())

# =========================
# 1. ENCODE LABEL (TARGET)
# =========================
le = LabelEncoder()
df['trend_label'] = le.fit_transform(df['trend'])

# mapping reference
label_mapping = dict(zip(le.classes_, le.transform(le.classes_)))
print("\nLabel Mapping:", label_mapping)

# =========================
# 2. FEATURE SELECTION
# =========================
# 🔥 Only use numeric + meaningful columns
features = df[['monthly_sales', 'previous_sales', 'sales_change']]

target = df['trend_label']

# =========================
# 3. NORMALIZATION
# =========================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(features)

# =========================
# 4. TRAIN TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, target, test_size=0.2, random_state=42
)

print("\nTrain Shape:", X_train.shape)
print("Test Shape:", X_test.shape)

# =========================
# SAVE (IMPORTANT FOR MODEL FILE)
# =========================
import joblib

joblib.dump(scaler, "scaler.pkl")
joblib.dump(le, "label_encoder.pkl")

print("\n PREPROCESSING DONE!")