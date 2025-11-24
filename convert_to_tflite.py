# convert_to_tflite.py  (run on PC)
import tensorflow as tf
import numpy as np
import glob
from PIL import Image

# Paths
keras_model_path = "plant_model.keras"   # or plant_model.h5
tflite_path = "plant_model.tflite"

# Load Keras model
model = tf.keras.models.load_model(keras_model_path)
print("Loaded model:", keras_model_path)

# SIMPLE (no quant): export baseline TFLite
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()
open("plant_model_float32.tflite", "wb").write(tflite_model)
print("Saved float32 TFLite:", "plant_model_float32.tflite")

# DYNAMIC RANGE QUANTIZATION (smaller, somewhat faster)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model_dyn = converter.convert()
open("plant_model_dynamic.tflite", "wb").write(tflite_model_dyn)
print("Saved dynamic-range quant TFLite:", "plant_model_dynamic.tflite")

# FULL INTEGER QUANTIZATION (best speed on CPU, good to use if you have a rep dataset)
# Prepare representative dataset generator (100 images recommended)
# update path to your dataset
image_paths = glob.glob("Dataset/**/*.[jJ][pP][gG]", recursive=True)
image_paths = image_paths[:200]  # limit to first 200 paths


def representative_dataset():
    for p in image_paths[:100]:
        img = Image.open(p).convert("RGB").resize((224, 224))
        arr = np.asarray(img).astype(np.float32)
        # if your model used MobileNet preprocessing, else use /255.0
        arr = (arr / 127.5) - 1.0
        arr = np.expand_dims(arr, axis=0)
        yield [arr]


converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_dataset
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
# specify input/output type (uint8 or int8)
converter.inference_input_type = tf.uint8
converter.inference_output_type = tf.uint8
tflite_model_int8 = converter.convert()
open("plant_model_int8.tflite", "wb").write(tflite_model_int8)
print("Saved int8 TFLite:", "plant_model_int8.tflite")
