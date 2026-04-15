from preprocess import load_images

data, labels = load_images("data/chest_xray/train")

print("Data shape:", data.shape)
print("Labels shape:", labels.shape)

# ✅ Extra check
print("Sample label:", labels[0])