import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Load your trained model (replace with your model path)
model = tf.keras.models.load_model("emotions.keras")

# Set page config
st.set_page_config(
    page_title="Happy or Sad Classifier",
    page_icon="😊",
    layout="centered"
)

# App Title
st.markdown(
    """
    <h1 style='text-align: center; color: #FF8C00; font-family: "Comic Sans MS", cursive;'> 
        🎭 Happy or Sad? 
    </h1>
    <p style='text-align: center; font-size:18px; color: #555;'>Upload a photo and let’s see how it feels!</p>
    """,
    unsafe_allow_html=True
)

# File uploader
uploaded_file = st.file_uploader("📷 Upload an Image", type=["jpg", "jpeg", "png"])

# Preprocessing function
def preprocess_image(image):
    img = image.resize((256, 256))  # match model input
    img_array = np.array(img) / 255.0
    return np.expand_dims(img_array, axis=0)  # shape (1, 256, 256, 3)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Preprocess & Predict
    processed_img = preprocess_image(image)
    prediction = model.predict(processed_img)
    pred_label = "Happy" if prediction[0][0] > 0.5 else "Sad"

    # Emotionally styled output
    if pred_label == "Happy":
        st.markdown(
            f"""
            <div style="text-align:center; padding:20px; border-radius:15px; background-color:#FFF8DC;">
                <h2 style="color:#FFD700; font-family: 'Comic Sans MS', cursive;">😊 Yay! This looks Happy!</h2>
                <p style="font-size:18px; color:#444;">Spread the good vibes ✨</p>
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f"""
            <div style="text-align:center; padding:20px; border-radius:15px; background-color:#F0F8FF;">
                <h2 style="color:#1E90FF; font-family: 'Comic Sans MS', cursive;">😢 Oh no... This looks Sad.</h2>
                <p style="font-size:18px; color:#444;">Sending you virtual hugs 💙</p>
            </div>
            """,
            unsafe_allow_html=True
        )
