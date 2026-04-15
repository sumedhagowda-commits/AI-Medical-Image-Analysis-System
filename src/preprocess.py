import cv2
import os
import numpy as np

IMG_SIZE = 224

def load_images(data_dir):
    data = []
    labels = []

    categories = ["NORMAL", "PNEUMONIA"]

    for category in categories:
        path = os.path.join(data_dir, category)
        label = categories.index(category)

        for img_name in os.listdir(path):
            try:
                img_path = os.path.join(path, img_name)

                image = cv2.imread(img_path)

                if image is None:
                    continue

                image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
                image = image / 255.0

                data.append(image)
                labels.append(label)

            except Exception as e:
                print("Error:", e)

    return np.array(data), np.array(labels)