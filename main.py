from src.predict import predict_image

image_path = r"C:\Users\Admin\Documents\Projects\AI-Medical-Image-Analysis\data\chest_xray\test\PNEUMONIA\person1_virus_6.jpeg"

result = predict_image(image_path)

print("\nFinal Prediction:", result)