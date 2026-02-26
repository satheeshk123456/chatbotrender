# server/model/predictor.py

import os
import tensorflow as tf
import pickle
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Disable oneDNN warnings (optional)
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

# Get current directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "chat_model.h5")
TOKENIZER_PATH = os.path.join(BASE_DIR, "tokenizer.pkl")
ENCODER_PATH = os.path.join(BASE_DIR, "label_encoder.pkl")

print("Loading model from:", MODEL_PATH)

# Load model
model = tf.keras.models.load_model(MODEL_PATH)

# Load tokenizer
with open(TOKENIZER_PATH, "rb") as f:
    tokenizer = pickle.load(f)

# Load label encoder
with open(ENCODER_PATH, "rb") as f:
    encoder = pickle.load(f)


# 🔥 Label → Real Response Mapping
responses = {
    "location": "Akshaya College is located in Tamil Nadu.",
    "courses": "We offer B.Sc CS, BCA, B.Com, B.E, B.Tech and more programs.",
    "incubation": "Our incubation center supports startups and innovation.",
    "contact": "You can contact us at +91-XXXXXXXXXX or visit our contact page.",
    "default": "Sorry, I didn’t understand. Please contact the college office for more details."
}


def get_answer(question: str):
    seq = tokenizer.texts_to_sequences([question])
    padded = pad_sequences(seq, maxlen=model.input_shape[1])

    prediction = model.predict(padded, verbose=0)

    label_index = prediction.argmax()
    label = encoder.inverse_transform([label_index])[0]

    # Return full answer instead of label
    return responses.get(label, responses["default"])