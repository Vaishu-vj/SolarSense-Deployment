import os
import json
import pickle
import numpy as np
import pandas as pd

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ============================================================
# 1. SETTINGS
# ============================================================

DATASET_DIR = "stage_dataset"

CLASS_NAMES = [
    "Underdried",
    "Early_Drying",
    "Fully_Dried",
    "Overdried"
]

IMG_SIZE = (224, 224)
BATCH_SIZE = 4


# ============================================================
# 2. CHECK DATASET
# ============================================================

print("\nChecking dataset...")

if not os.path.exists(DATASET_DIR):
    raise FileNotFoundError(
        "stage_dataset folder not found. "
        "Make sure it is inside the project folder."
    )

for class_name in CLASS_NAMES:

    folder = os.path.join(DATASET_DIR, class_name)

    if not os.path.exists(folder):
        raise FileNotFoundError(
            f"Missing folder: {folder}"
        )

    files = [
        f for f in os.listdir(folder)
        if f.lower().endswith(
            (".jpg", ".jpeg", ".png", ".webp")
        )
    ]

    print(f"{class_name}: {len(files)} image(s)")


# ============================================================
# 3. SAVE CLASS ORDER
# ============================================================

with open("class_names.json", "w") as f:
    json.dump(CLASS_NAMES, f, indent=4)

print("\nClass order:")
print(CLASS_NAMES)


# ============================================================
# 4. IMAGE DATASET
# ============================================================

print("\nLoading images...")

datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True
)

train_generator = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    classes=CLASS_NAMES,
    subset="training",
    shuffle=True
)



print("\nDetected class indices:")
print(train_generator.class_indices)


# ============================================================
# 5. MOBILE NET V2
# ============================================================

print("\nBuilding MobileNetV2 model...")

base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

# Freeze pretrained layers first
base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)

x = Dense(128, activation="relu")(x)
x = Dropout(0.3)(x)

output = Dense(
    len(CLASS_NAMES),
    activation="softmax"
)(x)

model = Model(
    inputs=base_model.input,
    outputs=output
)

model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# ============================================================
# 6. TRAIN CLASSIFIER
# ============================================================

print("\nTraining MobileNetV2...")

history = model.fit(
    train_generator,
    epochs=10
)


# ============================================================
# 7. FINE-TUNING
# ============================================================

print("\nStarting fine-tuning...")

base_model.trainable = True

# Keep most layers frozen
for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=Adam(learning_rate=0.00001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    train_generator,
    epochs=5
)


# ============================================================
# 8. SAVE MOBILE NET MODEL
# ============================================================

model.save("stage_model.keras")

print("\n====================================")
print("MobileNetV2 model saved!")
print("stage_model.keras")
print("====================================")


# ============================================================
# 9. CREATE SIMULATED SENSOR DATA
# ============================================================

print("\nCreating simulated sensor dataset...")

np.random.seed(42)

rows = []

for i in range(3000):

    stage_number = np.random.randint(0, 4)

    # Simulated temperature
    temperature = np.random.uniform(35, 65)

    # Simulated humidity
    humidity = np.random.uniform(20, 80)

    # Simulated weight loss
    weight_loss = np.random.uniform(5, 70)

    # Base remaining time according to stage
    stage_time = {
        0: 240,   # Underdried
        1: 150,   # Early drying
        2: 50,    # Fully dried
        3: 10     # Overdried
    }

    remaining_time = stage_time[stage_number]

    # Temperature effect
    remaining_time -= (temperature - 35) * 2

    # Humidity effect
    remaining_time += (humidity - 20) * 0.8

    # Weight loss effect
    remaining_time -= weight_loss * 0.7

    # Small random variation
    remaining_time += np.random.normal(0, 10)

    # Keep value positive
    remaining_time = max(0, remaining_time)

    rows.append([
        temperature,
        humidity,
        weight_loss,
        stage_number,
        remaining_time
    ])


sensor_df = pd.DataFrame(
    rows,
    columns=[
        "temperature",
        "humidity",
        "weight_loss",
        "stage_number",
        "remaining_time"
    ]
)

sensor_df.to_csv(
    "simulated_sensor_training_data.csv",
    index=False
)

print("Simulated sensor data saved!")


# ============================================================
# 10. TRAIN XGBOOST
# ============================================================

print("\nTraining XGBoost...")

X = sensor_df[
    [
        "temperature",
        "humidity",
        "weight_loss",
        "stage_number"
    ]
]

y = sensor_df["remaining_time"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

xgb_model = XGBRegressor(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="reg:squarederror",
    random_state=42
)

xgb_model.fit(
    X_train,
    y_train
)


# ============================================================
# 11. EVALUATE XGBOOST
# ============================================================

predictions = xgb_model.predict(X_test)

mae = mean_absolute_error(
    y_test,
    predictions
)

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        predictions
    )
)

print("\nXGBoost Results")
print("-------------------------")
print(f"MAE  : {mae:.2f} minutes")
print(f"RMSE : {rmse:.2f} minutes")


# ============================================================
# 12. SAVE XGBOOST
# ============================================================

with open("xgboost_model.pkl", "wb") as f:
    pickle.dump(xgb_model, f)

print("\n====================================")
print("XGBoost model saved!")
print("xgboost_model.pkl")
print("====================================")


# ============================================================
# 13. FINAL
# ============================================================

print("\n====================================")
print("TRAINING COMPLETED")
print("====================================")

print("\nFiles created:")

print("1. stage_model.keras")
print("2. class_names.json")
print("3. xgboost_model.pkl")
print("4. simulated_sensor_training_data.csv")

print("\nYou can now connect these models")
print("to your Streamlit SolarSense AI app.")