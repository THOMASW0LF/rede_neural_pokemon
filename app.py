import os
import json
import numpy as np
from io import BytesIO

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from PIL import Image
from tensorflow import keras


IMG_HEIGHT = 128
IMG_WIDTH = 128

MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "pokedex_model.keras")
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "pokedex_best.keras")
LABELS_PATH = os.path.join(MODEL_DIR, "class_names.json")
DESCRIPTIONS_PATH = "descriptions.json"


app = Flask(__name__, static_folder=".", static_url_path="")
CORS(app)


def load_model():
    model_path = BEST_MODEL_PATH if os.path.exists(BEST_MODEL_PATH) else MODEL_PATH

    if not os.path.exists(model_path):
        raise FileNotFoundError("Modelo não encontrado. Treine primeiro.")

    if not os.path.exists(LABELS_PATH):
        raise FileNotFoundError("Arquivo class_names.json não encontrado.")

    model = keras.models.load_model(model_path)

    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        class_names = json.load(f)

    return model, class_names

model, class_names = load_model()


DESCRIPTIONS_PATH = "descriptions.json"

if os.path.exists(DESCRIPTIONS_PATH):
    with open(DESCRIPTIONS_PATH, "r", encoding="utf-8") as f:
        descriptions = json.load(f)
else:
    descriptions = {}

@app.route("/")
def home():
    return send_from_directory(".", "index.html")

@app.route("/analisar", methods=["POST"])
def analisar():
    if "imagem" not in request.files:
        return jsonify({"erro": "Nenhuma imagem enviada."}), 400

    file = request.files["imagem"]

    img = Image.open(BytesIO(file.read())).convert("RGB")
    img = img.resize((IMG_WIDTH, IMG_HEIGHT))

    img_array = np.array(img, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array)[0]

    idx = int(np.argmax(predictions))
    nome = class_names[idx]
    confianca = float(predictions[idx]) * 100

    descricao = descriptions.get(nome, "Descrição não encontrada.")

    return jsonify({
        "nome": nome,
        "confianca": round(confianca, 2),
        "descricao": descricao
    })


if __name__ == "__main__":
    app.run(debug=True)