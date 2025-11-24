# save_model_and_labels.py
from tensorflow import keras

# 1) load your trained model in memory (only if not in same session)
model = keras.models.load_model("plant_model.keras")

# 2) save model (if not already saved)
# model.save("plant_model.keras")  # not needed if already exists

# 3) save labels
# <- replace if you have different class names
class_names = ["Healthy_plants", "Unhealthy_plants"]
with open("labels.txt", "w") as f:
    for c in class_names:
        f.write(c + "\n")

print("✅ Saved: plant_model.keras  and labels.txt")
