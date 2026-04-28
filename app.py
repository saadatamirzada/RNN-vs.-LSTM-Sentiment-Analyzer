
from flask import Flask, request, jsonify, render_template
from tensorflow.keras.models import load_model
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
import numpy as np

app = Flask(__name__)

MAX_WORDS = 10000
MAX_LEN   = 200

print("Loading models...")
rnn_model  = load_model("simple_rnn_model.h5")
lstm_model = load_model("lstm_model.h5")
print("Models loaded.")

word_index = imdb.get_word_index()
word_index = {word: (index + 3) for word, index in word_index.items()}
word_index["<PAD>"]     = 0
word_index["<START>"]   = 1
word_index["<UNK>"]     = 2
word_index["<UNUSED>"]  = 3

def text_to_sequence(text):
    words = text.lower().split()
    sequence = []
    for word in words:
        clean = word.strip('.,!?;:\'"()-')
        index = word_index.get(clean, 2) 
        if index < MAX_WORDS:
            sequence.append(index)
        else:
            sequence.append(2)
    padded = pad_sequences([sequence], maxlen=MAX_LEN)
    return padded

def make_result(score):
    label = "Positive" if score >= 0.5 else "Negative"
    return {"score": round(float(score), 4), "label": label}

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    text = data.get("text", "").strip()

    if not text:
        return jsonify({"error": "No text provided"}), 400

    sequence = text_to_sequence(text)

    rnn_score  = rnn_model.predict(sequence,  verbose=0)[0][0]
    lstm_score = lstm_model.predict(sequence, verbose=0)[0][0]

    return jsonify({
        "rnn_result":  make_result(rnn_score),
        "lstm_result": make_result(lstm_score)
    })

if __name__ == "__main__":
    app.run(debug=True, port=5000)