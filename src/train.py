import os
import sys

# Fix import path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from preprocess import load_images
from model import build_model
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# Load dataset
data_dir = "data/chest_xray/train"
data, labels = load_images(data_dir)

print("Data Loaded:", data.shape)

# Split dataset
X_train, X_val, y_train, y_val = train_test_split(
    data, labels, test_size=0.2, random_state=42
)

# Build model
model = build_model()

print("Model Built Successfully")

# Train model
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=5,
    batch_size=32
)

# Save model
os.makedirs("models", exist_ok=True)
model.save("models/model.h5")

# Plot accuracy
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.legend()
plt.title("Accuracy Graph")

os.makedirs("outputs", exist_ok=True)
plt.savefig("outputs/accuracy.png")

print("Training Completed Successfully!")