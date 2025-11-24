import tensorflow as tf
import os

# ------------------------------
# Step 1: Load dataset
# ------------------------------
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

train_ds = tf.keras.utils.image_dataset_from_directory(
    "Dataset",   # ✅ capital D matches your folder
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    "Dataset",   # ✅ capital D again
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE
)

class_names = train_ds.class_names
print("✅ Classes found:", class_names)

# ------------------------------
# Step 2: Normalize images
# ------------------------------
normalization_layer = tf.keras.layers.Rescaling(1./255)
train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))
val_ds = val_ds.map(lambda x, y: (normalization_layer(x), y))

# ------------------------------
# Step 3: Build model (MobileNetV2 Transfer Learning)
# ------------------------------
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

# Enable fine-tuning
base_model.trainable = True

# Optional: freeze only first 100 layers to speed training
for layer in base_model.layers[:100]:
    layer.trainable = False
model = tf.keras.Sequential([
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(len(class_names), activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
# ------------------------------
# Step 4: Train model
# ------------------------------
history = model.fit(train_ds, validation_data=val_ds, epochs=20)

# ------------------------------
# Step 5: Save trained model
# ------------------------------
model.save("plant_model.keras")
print("✅ Model saved as plant_model.keras")
