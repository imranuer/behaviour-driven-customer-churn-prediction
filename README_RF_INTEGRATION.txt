RANDOM FOREST INTEGRATION GUIDE

This package integrates the best Random Forest model into the current Flask system.

IMPORTANT:
- app.py does not need to be changed.
- templates/ and static/ do not need to be changed.
- predict.py will be replaced so it uses Random Forest instead of ANN.
- Keep products.csv, orders.csv, order_items.csv, and events.csv in the main project folder.

STEP 1: Copy these files into the main project folder:
- train_behavior_random_forest.py
- predict.py

STEP 2: Run:
python train_behavior_random_forest.py

This creates:
- rf_churn_model.pkl
- rf_churn_features.pkl
- rf_churn_training_dataset.csv

STEP 3: Run:
python app.py

The system will now use Random Forest for churn probability.

Best Random Forest parameters based on clean tuning:
- n_estimators = 200
- max_depth = 15
- min_samples_split = 5

Forecast month is handled using actual monthly data during training. No manual +0.08 or +0.15 risk effect is used.
