import cv2
import numpy as np
import tensorflow as tf
import sys
import os
print("Files in Healthy_plants:", os.listdir("Dataset/Healthy_plants"))

# Load model
model = tf.keras.models.load_model("plant_model.keras")

# Match your folder structure
class_names = ["Healthy_plants", "Unhealthy_plants"]

# Choose an image to test
# If no argument given, default to one test image
if len(sys.argv) > 1:
    test_image = sys.argv[1]
else:
    test_image = "Dataset/Healthy_plants/h_ (1).JPG"
print("🔎 Loading:", test_image)
img = cv2.imread(test_image)

if img is None:
    print("⚠️ Image not found. Check path and filename!")
    exit()

# Preprocess
IMAGE_SIZE = (224, 224)
img_resized = cv2.resize(img, IMAGE_SIZE)
img_array = np.expand_dims(img_resized / 255.0, axis=0)

# Predict
predictions = model.predict(img_array)
pred_class = np.argmax(predictions[0])
confidence = predictions[0][pred_class]

print("🔮 Prediction:", class_names[pred_class])
print("📊 Confidence:", confidence)
print("All class probabilities:", predictions[0])

print(f"✅ Prediction: {class_names[pred_class]} ({confidence:.2f}%)")

# Show result
cv2.putText(img, f"{class_names[pred_class]} ({confidence:.1f}%)",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
cv2.imshow("Result", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
