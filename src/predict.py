import cv2
import numpy as np
import tensorflow as tf

model = tf.keras.models.load_model("models/model.h5")

def predict_image(img_path):
    img = cv2.imread(img_path)

    if img is None:
        return "Invalid image"

    img = cv2.resize(img, (224,224))
    img = img / 255.0
    img = np.reshape(img, (1,224,224,3))

    prediction = model.predict(img)[0][0]

    if prediction > 0.5:
        return "PNEUMONIA"
    else:
        return "NORMAL"