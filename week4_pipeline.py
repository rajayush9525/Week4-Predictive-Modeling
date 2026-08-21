"""
Week 4: Predictive Modeling and Optimization in Logistics Systems
Target: Delivery Time (hours) prediction using simulated logistics dataset
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, KFold, GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.optimize import linprog
import json

np.random.seed(42)

# -----------------------------------------------------------------------
# STEP 1: PROBLEM DEFINITION AND DATA SIMULATION
# -----------------------------------------------------------------------
# Problem: Forecast delivery time (in hours) for a shipment based on
# distance, package weight, traffic conditions, weather, warehouse
# processing delay, carrier type, and route type. Accurate delivery-time
# forecasts let the operations team set realistic customer ETAs, flag
# high-risk shipments in advance, and plan driver/vehicle allocation.

N = 3000

distance_km = np.round(np.random.gamma(shape=3.0, scale=60, size=N), 1)          # right-skewed distances
package_weight_kg = np.round(np.random.gamma(shape=2.0, scale=4.5, size=N), 2)   # right-skewed weights
num_stops = np.random.poisson(3, size=N) + 1                                     # stops before final delivery
traffic_index = np.clip(np.random.normal(5, 2, size=N), 0, 10)                   # 0=free flow,10=gridlock
warehouse_delay_hr = np.abs(np.random.normal(1.2, 0.8, size=N))                  # dispatch delay
weather_condition = np.random.choice(
    ["Clear", "Rain", "Fog", "Storm"], size=N, p=[0.6, 0.22, 0.12, 0.06]
)
carrier_type = np.random.choice(["Own Fleet", "Third-Party", "Express Partner"], size=N, p=[0.45, 0.35, 0.20])
route_type = np.random.choice(["Urban", "Highway", "Rural"], size=N, p=[0.5, 0.3, 0.2])

weather_penalty = {"Clear": 0.0, "Rain": 1.1, "Fog": 1.6, "Storm": 3.2}[np.random.choice(1)] if False else None
weather_penalty_map = {"Clear": 0.0, "Rain": 1.1, "Fog": 1.6, "Storm": 3.2}
carrier_speed_map = {"Own Fleet": 1.0, "Third-Party": 1.15, "Express Partner": 0.85}
route_speed_map = {"Urban": 1.25, "Highway": 0.8, "Rural": 1.05}

base_speed_kmph = 42
effective_speed = base_speed_kmph / np.array([carrier_speed_map[c] * route_speed_map[r]
                                               for c, r in zip(carrier_type, route_type)])

travel_time_hr = distance_km / effective_speed
stop_time_hr = num_stops * np.random.uniform(0.15, 0.35, size=N)
traffic_time_hr = traffic_index * 0.18
weather_time_hr = np.array([weather_penalty_map[w] for w in weather_condition])
weight_time_hr = np.log1p(package_weight_kg) * 0.12

noise = np.random.normal(0, 0.9, size=N)

delivery_time_hr = (
    travel_time_hr + stop_time_hr + traffic_time_hr + weather_time_hr
    + weight_time_hr + warehouse_delay_hr + noise
)
delivery_time_hr = np.clip(delivery_time_hr, 0.5, None)

df = pd.DataFrame({
    "distance_km": distance_km,
    "package_weight_kg": package_weight_kg,
    "num_stops": num_stops,
    "traffic_index": np.round(traffic_index, 2),
    "warehouse_delay_hr": np.round(warehouse_delay_hr, 2),
    "weather_condition": weather_condition,
    "carrier_type": carrier_type,
    "route_type": route_type,
    "delivery_time_hr": np.round(delivery_time_hr, 2),
})

df.to_csv("logistics_week4_dataset.csv", index=False)
print("Dataset shape:", df.shape)
print(df.head(5).to_string())
print("\nTarget summary:\n", df["delivery_time_hr"].describe())

# -----------------------------------------------------------------------
# STEP 2: MODEL SELECTION AND IMPLEMENTATION
# -----------------------------------------------------------------------
target = "delivery_time_hr"
numeric_features = ["distance_km", "package_weight_kg", "num_stops", "traffic_index", "warehouse_delay_hr"]
categorical_features = ["weather_condition", "carrier_type", "route_type"]

X = df[numeric_features + categorical_features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

preprocessor = ColumnTransformer(transformers=[
    ("num", StandardScaler(), numeric_features),
    ("cat", OneHotEncoder(drop="first"), categorical_features),
])

models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42, max_depth=8),
    "Random Forest": RandomForestRegressor(random_state=42, n_estimators=200, max_depth=10),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42, n_estimators=200, max_depth=3, learning_rate=0.08),
}

results = {}
fitted_pipelines = {}

for name, model in models.items():
    pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="neg_root_mean_squared_error")

    results[name] = {
        "RMSE": round(rmse, 3),
        "MAE": round(mae, 3),
        "R2": round(r2, 4),
        "CV_RMSE_mean": round(-cv_scores.mean(), 3),
        "CV_RMSE_std": round(cv_scores.std(), 3),
    }
    fitted_pipelines[name] = pipe

print("\nModel comparison:")
for name, m in results.items():
    print(name, m)

# -----------------------------------------------------------------------
# STEP 3: HYPERPARAMETER TUNING ON BEST CANDIDATE (Gradient Boosting / RF)
# -----------------------------------------------------------------------
best_name = min(results, key=lambda k: results[k]["RMSE"])
print("\nBest baseline model by test RMSE:", best_name)

rf_pipe = Pipeline(steps=[("preprocessor", preprocessor),
                           ("model", RandomForestRegressor(random_state=42))])

param_grid = {
    "model__n_estimators": [150, 250],
    "model__max_depth": [8, 12, None],
    "model__min_samples_leaf": [1, 3],
}

grid = GridSearchCV(rf_pipe, param_grid, cv=3, scoring="neg_root_mean_squared_error", n_jobs=-1)
grid.fit(X_train, y_train)

best_rf = grid.best_estimator_
tuned_preds = best_rf.predict(X_test)
tuned_rmse = np.sqrt(mean_squared_error(y_test, tuned_preds))
tuned_mae = mean_absolute_error(y_test, tuned_preds)
tuned_r2 = r2_score(y_test, tuned_preds)

print("\nBest RF params:", grid.best_params_)
print("Tuned RF -> RMSE:", round(tuned_rmse, 3), "MAE:", round(tuned_mae, 3), "R2:", round(tuned_r2, 4))

# Feature importance from tuned RF
ohe_cols = list(best_rf.named_steps["preprocessor"].named_transformers_["cat"].get_feature_names_out(categorical_features))
all_feature_names = numeric_features + ohe_cols
importances = best_rf.named_steps["model"].feature_importances_
feat_imp = sorted(zip(all_feature_names, importances), key=lambda x: -x[1])[:8]
print("\nTop feature importances:")
for f, imp in feat_imp:
    print(f"  {f}: {round(imp, 4)}")

# -----------------------------------------------------------------------
# STEP 4: OPTIMIZATION -- FLEET / ROUTE ALLOCATION USING LP
# -----------------------------------------------------------------------
# Use the model's insight (traffic_index and route_type are high-impact
# drivers of delivery time) to build a linear program that assigns a
# fixed number of daily shipments across 3 carrier options to MINIMIZE
# total predicted delivery time + cost, subject to capacity constraints.

# Predicted avg delivery time per (carrier, route) combo using the tuned model
combo_rows = []
for carrier in ["Own Fleet", "Third-Party", "Express Partner"]:
    for route in ["Urban", "Highway", "Rural"]:
        sub = pd.DataFrame({
            "distance_km": [df["distance_km"].mean()],
            "package_weight_kg": [df["package_weight_kg"].mean()],
            "num_stops": [df["num_stops"].mean()],
            "traffic_index": [df["traffic_index"].mean()],
            "warehouse_delay_hr": [df["warehouse_delay_hr"].mean()],
            "weather_condition": ["Clear"],
            "carrier_type": [carrier],
            "route_type": [route],
        })
        pred_time = best_rf.predict(sub)[0]
        combo_rows.append({"carrier": carrier, "route": route, "pred_hours": round(pred_time, 2)})

combo_df = pd.DataFrame(combo_rows)
print("\nPredicted delivery time by carrier/route combination:")
print(combo_df.to_string(index=False))

# Cost per shipment (₹, illustrative) by carrier
cost_per_shipment = {"Own Fleet": 180, "Third-Party": 140, "Express Partner": 260}
# Daily capacity per carrier (max shipments/day)
capacity = {"Own Fleet": 220, "Third-Party": 300, "Express Partner": 90}
total_daily_shipments = 500

carriers = ["Own Fleet", "Third-Party", "Express Partner"]
avg_time_by_carrier = combo_df.groupby("carrier")["pred_hours"].mean().to_dict()

# Objective: minimize weighted sum of (time_hr * time_weight + cost * cost_weight) * x_i
time_weight = 25   # ₹ equivalent penalty per predicted hour of delivery time
cost_weight = 1

c = [avg_time_by_carrier[carrier] * time_weight + cost_per_shipment[carrier] * cost_weight for carrier in carriers]

A_ub = [[1 if i == j else 0 for j in range(len(carriers))] for i in range(len(carriers))]
b_ub = [capacity[carrier] for carrier in carriers]

A_eq = [[1, 1, 1]]
b_eq = [total_daily_shipments]

bounds = [(0, capacity[carrier]) for carrier in carriers]

lp_result = linprog(c=c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")

print("\nLinear Programming Optimization Result:")
print("Status:", lp_result.message)
allocation = {carrier: round(x, 1) for carrier, x in zip(carriers, lp_result.x)}
print("Optimal shipment allocation:", allocation)
print("Minimized objective value:", round(lp_result.fun, 2))

total_cost = sum(allocation[c_] * cost_per_shipment[c_] for c_ in carriers)
weighted_time = sum(allocation[c_] * avg_time_by_carrier[c_] for c_ in carriers) / total_daily_shipments
print("Total daily cost (₹):", round(total_cost, 2))
print("Fleet-wide weighted avg delivery time (hr):", round(weighted_time, 2))

# Save all results to JSON for the report
summary = {
    "dataset_shape": df.shape,
    "model_results": results,
    "best_baseline_model": best_name,
    "tuned_rf_params": grid.best_params_,
    "tuned_rf_metrics": {"RMSE": round(tuned_rmse, 3), "MAE": round(tuned_mae, 3), "R2": round(tuned_r2, 4)},
    "top_features": [(f, round(float(imp), 4)) for f, imp in feat_imp],
    "combo_predictions": combo_df.to_dict(orient="records"),
    "lp_allocation": allocation,
    "lp_total_cost": round(total_cost, 2),
    "lp_weighted_avg_time": round(weighted_time, 2),
}

with open("week4_results.json", "w") as f:
    json.dump(summary, f, indent=2, default=str)

print("\nAll results saved to week4_results.json")
