import tensorflow as tf
import streamlit as st
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Page settings
st.set_page_config(page_title="AI Text Predictor", layout="centered")

# Title
st.title("🧠 Intelligent Text Prediction System")
st.write("Deep Learning based Next Word Prediction (LSTM / Bi-LSTM / GRU)")

# Model selection
model_choice = st.selectbox("Select Model", ["LSTM", "Bi-LSTM", "GRU"])

# Load tokenizer
tokenizer = pickle.load(open("tokenizer.pkl", "rb"))

# Load selected model
if model_choice == "LSTM":
    model = load_model("lstm_model.h5")
elif model_choice == "Bi-LSTM":
    model = load_model("bilstm_model.h5")
else:
    model = load_model("gru_model.h5")

# Input box
text = st.text_input("Enter your text")

# Warning if empty
if len(text.strip()) == 0:
    st.warning("⚠️ Please enter some text")

# Prediction button
if st.button("🔍 Predict Next Word"):

    if len(text.strip()) == 0:
        st.error("❌ Input cannot be empty")

    else:
        token_list = tokenizer.texts_to_sequences([text])[0]
        token_list = pad_sequences([token_list], maxlen=5, padding='pre')

        predicted = model.predict(token_list)

        output_word = ""

        for word, index in tokenizer.word_index.items():
            if index == np.argmax(predicted):
                output_word = word
                break

        st.success(f"✅ Next Word: {output_word}")
