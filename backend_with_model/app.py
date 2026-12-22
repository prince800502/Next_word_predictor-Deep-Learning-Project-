import os
import pickle
import numpy as np
from flask import Flask, render_template, request, jsonify
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

app = Flask(__name__)

# Load model & tokenizer (exact filenames from your folder)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "lstm_next_word (1).keras")
TOKENIZER_PATH = os.path.join(BASE_DIR, "tokenizer.pkl")

print("Loading model and tokenizer...")
model = load_model(MODEL_PATH)
with open(TOKENIZER_PATH, "rb") as f:
    tokenizer = pickle.load(f)

# Auto-detect max_len from model input shape
MAX_LEN = model.input_shape[1]
INDEX_WORD = tokenizer.index_word
print(f"Loaded! MAX_LEN = {MAX_LEN}")


def sample_with_temperature(preds, temperature=0.8):
    preds = np.asarray(preds).astype("float64")
    if temperature <= 0.15:
        return int(np.argmax(preds))
    preds = np.log(preds + 1e-8) / temperature
    exp_preds = np.exp(preds - np.max(preds))
    preds = exp_preds / np.sum(exp_preds)
    return int(np.random.choice(len(preds), p=preds))


@app.route("/")
def home():
    return render_template("index.html", max_len=MAX_LEN)


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    seed_text = (data.get("text") or "").strip().lower()
    num_words = max(1, min(int(data.get("num_words", 6)), 25))
    temperature = float(data.get("temperature", 0.7))

    if not seed_text:
        return jsonify({"error": "Please enter a starting phrase."}), 400

    # Top-5 immediate next-word candidates for the UI chips
    first_tokens = tokenizer.texts_to_sequences([seed_text])[0]
    first_padded = pad_sequences([first_tokens], maxlen=MAX_LEN, padding="pre")
    first_probs = model.predict(first_padded, verbose=0)[0]

    top_indices = np.argsort(first_probs)[-5:][::-1]
    suggestions = [
        {"word": INDEX_WORD.get(int(idx), ""), "prob": round(float(first_probs[idx]) * 100, 1)}
        for idx in top_indices
        if INDEX_WORD.get(int(idx), "")
    ]

    # Full sequence generation
    generated = seed_text
    added_words = []
    for _ in range(num_words):
        token_list = tokenizer.texts_to_sequences([generated])[0]
        padded = pad_sequences([token_list], maxlen=MAX_LEN, padding="pre")
        probs = model.predict(padded, verbose=0)[0]
        next_idx = sample_with_temperature(probs, temperature)
        next_word = INDEX_WORD.get(next_idx, "")
        if not next_word:
            break
        generated += " " + next_word
        added_words.append(next_word)

    return jsonify({
        "seed": seed_text,
        "generated": generated,
        "added_words": added_words,
        "suggestions": suggestions
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)