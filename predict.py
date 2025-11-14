import tensorflow as tf
import tensorflow_datasets as tfds
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import sys
import os

# Load the model
model = tf.keras.models.load_model("stanford_dog_model.keras")

# Load the class names from Stanford Dogs dataset
_, ds_info = tfds.load("stanford_dogs", with_info=True)
class_names = ds_info.features["label"].names

# Clean label to remove the code before the breed name
def clean_label(raw_label):
    name = raw_label.split('-')[-1].replace("_", " ")
    return name.title()

# Preprocess input image
def preprocess_image(image_path):
    img = Image.open(image_path).convert("RGB").resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img, img_array

# Get input image path
if len(sys.argv) != 2:
    print("Usage: python predict.py path_to_image.jpg")
    sys.exit(1)

image_path = sys.argv[1]
if not os.path.exists(image_path):
    print(f"Error: File not found -> {image_path}")
    sys.exit(1)

# Run prediction
original_image, processed_image = preprocess_image(image_path)
predictions = model.predict(processed_image)
predicted_index = np.argmax(predictions[0])
predicted_label_raw = class_names[predicted_index]
predicted_label = clean_label(predicted_label_raw)
confidence = predictions[0][predicted_index] * 100

# Show result
plt.imshow(original_image)
plt.axis("off")
plt.title(f"🐶 {predicted_label} ({confidence:.2f}%)", fontsize=14)
plt.tight_layout()
plt.show()
