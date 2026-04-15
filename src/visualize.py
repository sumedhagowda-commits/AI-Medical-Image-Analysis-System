import cv2
import os
import matplotlib.pyplot as plt

def show_samples(data_dir):
    categories = ["NORMAL", "PNEUMONIA"]

    plt.figure(figsize=(10,5))

    for i, category in enumerate(categories):
        path = os.path.join(data_dir, category)

        # Get valid image
        for file in os.listdir(path):
            img_path = os.path.join(path, file)

            # Skip non-files
            if not os.path.isfile(img_path):
                continue

            img = cv2.imread(img_path)

            # Skip invalid images
            if img is None:
                continue

            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            plt.subplot(1,2,i+1)
            plt.imshow(img)
            plt.title(category)
            plt.axis("off")

            break  # stop after one valid image

    plt.show()

show_samples("data/chest_xray/train")