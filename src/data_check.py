import os

def count_images(path):
    for category in os.listdir(path):

        category_path = os.path.join(path, category)

        # ✅ Skip files like .DS_Store
        if not os.path.isdir(category_path):
            continue

        print(f"\nCategory: {category}")
        print("Number of images:", len(os.listdir(category_path)))

count_images("data/chest_xray/train")