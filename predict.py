import pandas as pd
import joblib


# =========================================================
# LOAD RANDOM FOREST MODEL FILES
# =========================================================
model = joblib.load("rf_churn_model.pkl")
feature_columns = joblib.load("rf_churn_features.pkl")


# =========================================================
# HELPER FUNCTION
# =========================================================
def safe_number(value, default=0.0):
    """Convert a value to a number without breaking prediction requests."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


# =========================================================
# CREATE MODEL FEATURES FROM THE AUTO-FILLED FORM DATA
# =========================================================
def build_prediction_row(input_data):
    """
    Build one model-ready row from the selected product/brand and the
    behaviour values automatically populated in the dashboard form.
    """
    product_type = str(input_data.get("product_type", "")).lower().strip()
    brand = str(input_data.get("brand", "")).lower().strip()
    forecast_month = int(safe_number(input_data.get("forecast_month", 1), 1))

    total_orders = safe_number(input_data.get("total_orders"))
    total_spent = safe_number(input_data.get("total_spent"))
    avg_order_value = safe_number(input_data.get("avg_order_value"))
    total_quantity = safe_number(input_data.get("total_quantity"))
    days_since_last_order = safe_number(input_data.get("days_since_last_order"))

    view_count = safe_number(input_data.get("view_count"))
    cart_count = safe_number(input_data.get("cart_count"))
    purchase_count = safe_number(input_data.get("purchase_count"))
    wishlist_count = safe_number(input_data.get("wishlist_count"))
    total_events = safe_number(input_data.get("total_events"))
    conversion_rate = safe_number(input_data.get("conversion_rate"))

    cart_abandon_rate = (
        max((cart_count - purchase_count) / cart_count, 0)
        if cart_count > 0
        else 0
    )

    return {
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
        "cart_abandon_rate": cart_abandon_rate
    }


# =========================================================
# PREDICTION FUNCTION USED BY app.py
# =========================================================
def predict_churn(input_data):
    try:
        row = build_prediction_row(input_data)

        df = pd.DataFrame([row])
        df = pd.get_dummies(df)
        df = df.reindex(columns=feature_columns, fill_value=0)
        df = df.astype(float)

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(df)[0]
            class_labels = list(model.classes_)

            if 1 in class_labels:
                churn_index = class_labels.index(1)
                prob = float(probabilities[churn_index])
            else:
                prob = 0.0
        else:
            prob = float(model.predict(df)[0])

        prob = max(0.0, min(prob, 1.0))

        print("\nRANDOM FOREST INPUT:")
        print(df)
        print("\nRF CHURN PROBABILITY:", prob)

        return prob

    except Exception as e:
        print("\nPrediction Error:", e)
        return None