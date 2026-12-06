import os
import re
import json
import pickle

import numpy as np
import pandas as pd
import streamlit as st

import nltk
import emoji
import contractions
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Look for the saved files in "saved_models/" next to app.py, or next to app.py itself
APP_DIR = os.path.dirname(os.path.abspath(__file__))
SAVE_DIR = os.path.join(APP_DIR, "saved_models")
if not os.path.exists(os.path.join(SAVE_DIR, "keras_tokenizer.pkl")):
    SAVE_DIR = APP_DIR
BERT_DIR = os.path.join(SAVE_DIR, "bert_sentiment_model")

for resource in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]:
    nltk.download(resource, quiet=True)

# ---------- same preprocessing as the notebook ----------
negation_words = {"not", "no", "nor", "never"}
stop_words = set(stopwords.words("english")) - negation_words
lemmatizer = WordNetLemmatizer()


def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"@\w+", "", text)
    text = emoji.demojize(text, delimiters=(" ", " "))
    text = contractions.fix(text)
    text = text.replace("#", "")
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    words = word_tokenize(text)
    words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words]
    return " ".join(words)


def light_clean(text):
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "@user", text)
    return re.sub(r"\s+", " ", text).strip()


# ---------- load everything once ----------
@st.cache_resource
def load_artifacts():
    with open(os.path.join(SAVE_DIR, "keras_tokenizer.pkl"), "rb") as f:
        tokenizer = pickle.load(f)
    with open(os.path.join(SAVE_DIR, "label_encoder.pkl"), "rb") as f:
        encoder = pickle.load(f)
    with open(os.path.join(SAVE_DIR, "sequence_config.json")) as f:
        config = json.load(f)

    models = {}
    for name, file in [("LSTM", "lstm_model.keras"), ("Simple RNN", "rnn_model.keras")]:
        path = os.path.join(SAVE_DIR, file)
        if os.path.exists(path):
            models[name] = tf.keras.models.load_model(path)

    if os.path.exists(BERT_DIR):
        from transformers import pipeline  # only needed when the BERT model is available
        models["DistilBERT"] = pipeline(
            "text-classification", model=BERT_DIR, top_k=None,
            truncation=True, max_length=128,
        )
    return tokenizer, encoder, config, models


if not os.path.exists(os.path.join(SAVE_DIR, "keras_tokenizer.pkl")):
    st.error("Model files not found. Upload the saved_models folder (keras_tokenizer.pkl, "
             "label_encoder.pkl, sequence_config.json, lstm_model.keras, rnn_model.keras) to the repo.")
    st.stop()

tokenizer, encoder, config, models = load_artifacts()
class_names = list(encoder.classes_)


def predict(model_name, text):
    if model_name == "DistilBERT":
        scores = {r["label"]: r["score"] for r in models[model_name]([light_clean(text)])[0]}
        probs = np.array([scores[c] for c in class_names])
    else:
        seq = tokenizer.texts_to_sequences([clean_text(text)])
        padded = pad_sequences(seq, maxlen=config["max_len"],
                               padding=config["padding"], truncating=config["truncating"])
        probs = models[model_name].predict(padded, verbose=0)[0]
    return class_names[int(np.argmax(probs))], probs


st.set_page_config(page_title="Tweet Sentiment Analyzer", page_icon="💬")
st.title("💬 COVID-19 Tweet Sentiment Analyzer")
st.write("Classify a tweet as **Negative**, **Neutral** or **Positive**.")

model_name = st.selectbox("Choose a model", list(models.keys()))
text = st.text_area("Enter a tweet", height=120,
                    placeholder="e.g. Supermarkets are empty again, this is terrible!")

if st.button("Predict"):
    if not text.strip():
        st.warning("Please enter some text.")
    else:
        label, probs = predict(model_name, text)
        icon = {"Negative": "😠", "Neutral": "😐", "Positive": "😊"}.get(label, "")
        st.subheader(f"Prediction: {label} {icon}")
        st.metric("Confidence", f"{probs.max():.2%}")
        st.bar_chart(pd.DataFrame({"Probability": probs}, index=class_names))

results_path = os.path.join(SAVE_DIR, "evaluation_results.csv")
if os.path.exists(results_path):
    with st.expander("Model evaluation results"):
        st.dataframe(pd.read_csv(results_path))
