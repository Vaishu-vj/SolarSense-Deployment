import joblib
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

rng = np.random.default_rng(42)
rows = []

# Stage baselines are illustrative remaining-time estimates in minutes.
stage_baseline = {1: 235, 2: 175, 3: 95, 4: 35}

for stage in range(1, 5):
    for _ in range(900):
        temperature = rng.uniform(30, 70)
        humidity = rng.uniform(15, 85)
        weight_loss = rng.uniform(0, 90)

        # Transparent demo relationship:
        # hotter air -> shorter time; more humidity -> longer time;
        # greater weight loss and later stage -> shorter time.
        remaining = (
            stage_baseline[stage]
            + (50 - temperature) * 2.0
            + (humidity - 45) * 1.25
            + (35 - weight_loss) * 1.15
            + rng.normal(0, 5)
        )
        remaining = float(np.clip(remaining, 0, 360))
        rows.append([temperature, humidity, weight_loss, stage, remaining])

df = pd.DataFrame(
    rows,
    columns=["temperature", "humidity", "weight_loss", "stage_number", "remaining_time"]
)
X = df[["temperature", "humidity", "weight_loss", "stage_number"]]
y = df["remaining_time"]

model = XGBRegressor(
    n_estimators=250,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.9,
    colsample_bytree=0.9,
    objective="reg:squarederror",
    random_state=42,
)
model.fit(X, y)
joblib.dump(model, "xgboost_model.pkl")
df.to_csv("simulated_drying_training_data.csv", index=False)

print("XGBoost demo model trained and saved as xgboost_model.pkl")
print("Simulated training rows:", len(df))
print("Also saved simulated_drying_training_data.csv")
print("Reminder: this dataset is illustrative, not real sensor data.")
