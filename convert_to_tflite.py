import tensorflow as tf

# Load your trained model
model = tf.keras.models.load_model("models/model.h5")

# Convert to TFLite
converter = tf.lite.TFLiteConverter.from_keras_model(model)

# OPTIONAL: Optimization (VERY IMPORTANT)
converter.optimizations = [tf.lite.Optimize.DEFAULT]

tflite_model = converter.convert()

# Save model
with open("models/model.tflite", "wb") as f:
    f.write(tflite_model)

print("✅ TFLite model created!")