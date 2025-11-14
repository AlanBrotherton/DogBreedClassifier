import streamlit as st
import tensorflow as tf
import tensorflow_datasets as tfds
import numpy as np
from PIL import Image

# Load the model
model = tf.keras.models.load_model("stanford_dog_model.keras")

# Load class names
_, ds_info = tfds.load("stanford_dogs", with_info=True)
class_names = ds_info.features["label"].names

# Clean label to remove the code before the breed name
def clean_label(raw_label):
    name = raw_label.split('-')[-1].replace("_", " ")
    return name.title()

# Preprocess uploaded image
def preprocess_image(image: Image.Image):
    img = image.convert("RGB").resize((224, 224))
    img_array = np.array(img) / 255.0
    return np.expand_dims(img_array, axis=0)

# Simple Streamlit app UI for demo purposes
st.set_page_config(page_title="Dog Breed Classifier", page_icon="🐶")
st.title("Dog Breed Classifier")
st.markdown("Upload an image of a dog to identify its breed!")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    processed = preprocess_image(image)
    predictions = model.predict(processed)
    predicted_index = np.argmax(predictions[0])
    predicted_label = clean_label(class_names[predicted_index])
    confidence = predictions[0][predicted_index] * 100

    st.subheader("Prediction:")
    st.markdown(f"**Breed:** {predicted_label}")
    st.markdown(f"**Confidence:** {confidence:.2f}%")
