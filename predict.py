import tensorflow as tf
import numpy as np
from tensorflow.keras.utils import load_img, img_to_array

# Load 4-stage model
model = tf.keras.models.load_model("stage_model.keras")

class_names = [
    "Stage_1_Wet",
    "Stage_2_Early_Drying",
    "Stage_3_Mid_Drying",
    "Stage_4_Ready"
]

# Test image
image_path = "test_stage.jpeg"

img = load_img(image_path, target_size=(224, 224))
img_array = img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)

prediction = model.predict(img_array)

predicted_class = np.argmax(prediction[0])
confidence = np.max(prediction[0]) * 100

print("Predicted Stage:", class_names[predicted_class])
print("Confidence:", round(confidence, 2), "%")