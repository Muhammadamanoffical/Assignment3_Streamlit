import streamlit as st
import numpy as np
from tensorflow import keras
from PIL import Image, ImageOps

st.title("🧠 Handwritten Digit Recognition")
st.write("Upload an image of a handwritten digit (0-9) and the model will predict it.")

MODEL_PATH = "mnist_model.h5"  # Make sure this file is in the repo

@st.cache_resource
def get_model():
    return keras.models.load_model(MODEL_PATH)

model = get_model()

def preprocess_image(img):
    img = img.convert("L")  # grayscale
    img = ImageOps.invert(img)
    img = img.resize((28,28))
    arr = np.array(img).astype("float32") / 255.0
    if arr.mean() > 0.7:
        arr = 1.0 - arr
    # Flatten if model trained on 784 input
    arr = arr.reshape(1, 784)
    return arr

uploaded_file = st.file_uploader("Upload Image", type=["png","jpg","jpeg"])

if uploaded_file is not None:
    img = Image.open(uploaded_file)
    st.image(img, caption="Uploaded Image")
    
    if st.button("Predict Digit"):
        x = preprocess_image(img)
        pred = model.predict(x)
        predicted_digit = np.argmax(pred, axis=1)[0]
        st.subheader(f"Predicted Digit: **{predicted_digit}**")
        st.bar_chart(pred[0])
