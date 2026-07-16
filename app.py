from flask import Flask, render_template, request, jsonify
from predict import predict_churn
import pandas as pd

app = Flask(__name__)

# =========================================================
# LOAD DATA
# =========================================================
products_df = pd.read_csv("products.csv")
orders_df = pd.read_csv("orders.csv")
order_items_df = pd.read_csv("order_items.csv")
events_df = pd.read_csv("events.csv")

# Standardize column names
products_df.columns = products_df.columns.str.lower()
orders_df.columns = orders_df.columns.str.lower()
order_items_df.columns = order_items_df.columns.str.lower()
events_df.columns = events_df.columns.str.lower()

# Standardize text values
products_df["category"] = products_df["category"].astype(str).str.lower().str.strip()
products_df["brand"] = products_df["brand"].astype(str).str.lower().str.strip()

# =========================================================
# CREATE MAIN MERGED DATA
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

# Create product_type for consistency with system input
merged_orders["product_type"] = (
    merged_orders["category"].astype(str).str.lower().str.strip()
)
merged_orders["brand"] = (
    merged_orders["brand"].astype(str).str.lower().str.strip()
)

# Convert numeric columns safely
if "quantity" in merged_orders.columns:
    merged_orders["quantity"] = pd.to_numeric(
        merged_orders["quantity"],
        errors="coerce"
    ).fillna(0)

if "price" in merged_orders.columns:
    merged_orders["price"] = pd.to_numeric(
        merged_orders["price"],
        errors="coerce"
    ).fillna(0)

if "total_amount" in merged_orders.columns:
    merged_orders["total_amount"] = pd.to_numeric(
        merged_orders["total_amount"],
        errors="coerce"
    ).fillna(0)
else:
    merged_orders["total_amount"] = (
        merged_orders["quantity"] * merged_orders["price"]
    )

# Convert order date
if "order_date" in merged_orders.columns:
    merged_orders["order_date"] = pd.to_datetime(
        merged_orders["order_date"],
        errors="coerce"
    )

# Event data with product details
events_full = pd.merge(
    events_df,
    products_df,
    on="product_id",
    how="left"
)

events_full["product_type"] = (
    events_full["category"].astype(str).str.lower().str.strip()
)
events_full["brand"] = (
    events_full["brand"].astype(str).str.lower().str.strip()
)

if "event_type" in events_full.columns:
    events_full["event_type"] = (
        events_full["event_type"].astype(str).str.lower().str.strip()
    )

if "event_timestamp" in events_full.columns:
    events_full["event_timestamp"] = pd.to_datetime(
        events_full["event_timestamp"],
        errors="coerce"
    )

# =========================================================
# DASHBOARD STATS
# =========================================================
total_products = products_df["category"].nunique()
total_brands = products_df["brand"].nunique()
total_users = orders_df["user_id"].nunique()

# =========================================================
# PRODUCT → BRAND MAP
# =========================================================
product_brand_map = (
    products_df.groupby("category")["brand"]
    .apply(lambda x: sorted(x.dropna().unique().tolist()))
    .to_dict()
)

# =========================================================
# HELPER FUNCTION
# =========================================================
def get_behaviour_summary(product_type, brand):
    product_type = str(product_type).lower().strip()
    brand = str(brand).lower().strip()

    filtered_orders = merged_orders[
        (merged_orders["product_type"] == product_type) &
        (merged_orders["brand"] == brand)
    ]

    filtered_events = events_full[
        (events_full["product_type"] == product_type) &
        (events_full["brand"] == brand)
    ]

    if filtered_orders.empty and filtered_events.empty:
        return {
            "total_orders": 0,
            "total_spent": 0,
            "avg_order_value": 0,
            "total_quantity": 0,
            "days_since_last_order": 0,
            "view_count": 0,
            "cart_count": 0,
            "purchase_count": 0,
            "wishlist_count": 0,
            "total_events": 0,
            "conversion_rate": 0
        }

    total_orders = (
        filtered_orders["order_id"].nunique()
        if "order_id" in filtered_orders.columns
        else len(filtered_orders)
    )

    total_spent = (
        filtered_orders["total_amount"].sum()
        if "total_amount" in filtered_orders.columns
        else 0
    )

    total_quantity = (
        filtered_orders["quantity"].sum()
        if "quantity" in filtered_orders.columns
        else 0
    )

    avg_order_value = total_spent / total_orders if total_orders > 0 else 0

    if (
        "order_date" in filtered_orders.columns
        and not filtered_orders["order_date"].dropna().empty
    ):
        latest_dataset_date = merged_orders["order_date"].max()
        last_order_date = filtered_orders["order_date"].max()
        days_since_last_order = (
            latest_dataset_date - last_order_date
        ).days
    else:
        days_since_last_order = 0

    if "event_type" in filtered_events.columns:
        view_count = len(
            filtered_events[filtered_events["event_type"] == "view"]
        )
        cart_count = len(
            filtered_events[filtered_events["event_type"] == "cart"]
        )
        event_purchase_count = len(
            filtered_events[filtered_events["event_type"] == "purchase"]
        )
        wishlist_count = len(
            filtered_events[filtered_events["event_type"] == "wishlist"]
        )
    else:
        view_count = 0
        cart_count = 0
        event_purchase_count = 0
        wishlist_count = 0

    purchase_count = (
        event_purchase_count
        if event_purchase_count > 0
        else total_orders
    )

    total_events = (
        view_count +
        cart_count +
        purchase_count +
        wishlist_count
    )

    conversion_rate = (
        purchase_count / view_count
        if view_count > 0
        else 0
    )

    return {
        "total_orders": int(total_orders),
        "total_spent": round(float(total_spent), 2),
        "avg_order_value": round(float(avg_order_value), 2),
        "total_quantity": int(total_quantity),
        "days_since_last_order": int(days_since_last_order),
        "view_count": int(view_count),
        "cart_count": int(cart_count),
        "purchase_count": int(purchase_count),
        "wishlist_count": int(wishlist_count),
        "total_events": int(total_events),
        "conversion_rate": round(float(conversion_rate), 2)
    }


# =========================================================
# AUTO-FILL API FOR HOME PAGE
# =========================================================
@app.route("/get_behavior_data")
def get_behavior_data():
    product_type = request.args.get("product_type", "")
    brand = request.args.get("brand", "")

    data = get_behaviour_summary(product_type, brand)
    return jsonify(data)


# =========================================================
# HOME PAGE
# =========================================================
@app.route("/", methods=["GET", "POST"])
def index():
    error = None
    prediction_results = []

    selected_product = None
    selected_brand = None

    if request.method == "POST":
        try:
            product_type = request.form.get("product_type")
            brand = request.form.get("brand")

            selected_product = product_type
            selected_brand = brand

            if not product_type or not brand:
                error = "Please select a product type and brand."

            else:
                # Keep auto-filled behaviour data unchanged.
                base_input_data = {
                    "product_type": product_type,
                    "brand": brand,
                    "total_orders": float(
                        request.form.get("total_orders", 0)
                    ),
                    "total_spent": float(
                        request.form.get("total_spent", 0)
                    ),
                    "avg_order_value": float(
                        request.form.get("avg_order_value", 0)
                    ),
                    "total_quantity": float(
                        request.form.get("total_quantity", 0)
                    ),
                    "days_since_last_order": float(
                        request.form.get("days_since_last_order", 0)
                    ),
                    "view_count": float(
                        request.form.get("view_count", 0)
                    ),
                    "cart_count": float(
                        request.form.get("cart_count", 0)
                    ),
                    "purchase_count": float(
                        request.form.get("purchase_count", 0)
                    ),
                    "wishlist_count": float(
                        request.form.get("wishlist_count", 0)
                    ),
                    "total_events": float(
                        request.form.get("total_events", 0)
                    ),
                    "conversion_rate": float(
                        request.form.get("conversion_rate", 0)
                    )
                }

                # Predict for months 1, 2, and 3 automatically.
                for month in range(1, 4):
                    input_data = {
                        **base_input_data,
                        "forecast_month": month
                    }

                    prob = predict_churn(input_data)

                    if prob is None:
                        error = (
                            "Prediction failed. Please check the model files "
                            "and input data."
                        )
                        prediction_results = []
                        break

                    if prob >= 0.7:
                        result = "High Churn Risk"
                        explanation = (
                            f"High churn risk detected for the next "
                            f"{month} month(s). Customers may stop purchasing. "
                            "Consider promotions, discounts, or retention campaigns."
                        )

                    elif prob >= 0.4:
                        result = "Moderate Churn Risk"
                        explanation = (
                            f"Moderate churn risk detected for the next "
                            f"{month} month(s). Sales are expected to remain "
                            "stable, but customer engagement should still be monitored."
                        )

                    else:
                        result = "Low Churn Risk"
                        explanation = (
                            f"Low churn probability detected for the next "
                            f"{month} month(s). Customer engagement is strong "
                            "and sales performance may improve."
                        )

                    prediction_results.append({
                        "month": month,
                        "result": result,
                        "explanation": explanation,
                        "accuracy_percentage": round(prob * 100, 2)
                    })

        except Exception as e:
            error = f"Error: {str(e)}"

    return render_template(
        "index.html",
        product_brand_map=product_brand_map,
        error=error,
        prediction_results=prediction_results,
        selected_product=selected_product,
        selected_brand=selected_brand,
        total_products=total_products,
        total_users=total_users,
        total_brands=total_brands
    )


# =========================================================
# PRODUCTS PAGE
# =========================================================
@app.route("/products", methods=["GET", "POST"])
def products():
    selected_product = None
    selected_brand = None

    total_purchase = 0
    total_view = 0
    total_cart = 0

    product_types = sorted(
        products_df["category"].dropna().unique().tolist()
    )
    brands = sorted(
        products_df["brand"].dropna().unique().tolist()
    )

    if request.method == "POST":
        selected_product = request.form.get("product_type")
        selected_brand = request.form.get("brand")

        summary = get_behaviour_summary(
            selected_product,
            selected_brand
        )

        total_purchase = summary["purchase_count"]
        total_view = summary["view_count"]
        total_cart = summary["cart_count"]

    return render_template(
        "products.html",
        product_types=product_types,
        brands=brands,
        selected_product=selected_product,
        selected_brand=selected_brand,
        total_purchase=total_purchase,
        total_view=total_view,
        total_cart=total_cart
    )


# =========================================================
# ORDERS PAGE
# =========================================================
@app.route("/orders", methods=["GET", "POST"])
def orders():
    selected_month = None
    selected_year = None
    top10 = []

    if request.method == "POST":
        selected_month = request.form.get("month")
        selected_year = request.form.get("year")

        if selected_month and selected_year:
            selected_month = int(selected_month)
            selected_year = int(selected_year)

            filtered = merged_orders.copy()

            filtered = filtered.dropna(subset=["order_date"])

            filtered["month_number"] = (
                filtered["order_date"].dt.month
            )
            filtered["year"] = filtered["order_date"].dt.year

            filtered = filtered[
                (filtered["month_number"] == selected_month) &
                (filtered["year"] == selected_year)
            ]

            if (
                "product_name" in filtered.columns
                and "brand" in filtered.columns
            ):
                top10 = (
                    filtered.groupby(["product_name", "brand"])
                    .size()
                    .reset_index(name="total_purchase")
                    .sort_values("total_purchase", ascending=False)
                    .head(10)
                    .to_dict("records")
                )

    return render_template(
        "orders.html",
        top10=top10,
        selected_month=selected_month,
        selected_year=selected_year
    )


# =========================================================
# RUN APP
# =========================================================
if __name__ == "__main__":
    app.run(debug=True)