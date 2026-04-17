#!/usr/bin/env python3
import json
import os
from pathlib import Path

import torch
from PIL import Image
from flask import Flask, jsonify, render_template, request
from torchvision import models, transforms


IDX_TO_DISEASE = {
    0: "Apple___Apple_scab",
    1: "Apple___Black_rot",
    2: "Apple___Cedar_apple_rust",
    3: "Apple___healthy",
    4: "Blueberry___healthy",
    5: "Cherry_(including_sour)___Powdery_mildew",
    6: "Cherry_(including_sour)___healthy",
    7: "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    8: "Corn_(maize)___Common_rust_",
    9: "Corn_(maize)___Northern_Leaf_Blight",
    10: "Corn_(maize)___healthy",
    11: "Grape___Black_rot",
    12: "Grape___Esca_(Black_Measles)",
    13: "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    14: "Grape___healthy",
    15: "Orange___Haunglongbing_(Citrus_greening)",
    16: "Peach___Bacterial_spot",
    17: "Peach___healthy",
    18: "Pepper,_bell___Bacterial_spot",
    19: "Pepper,_bell___healthy",
    20: "Potato___Early_blight",
    21: "Potato___Late_blight",
    22: "Potato___healthy",
    23: "Raspberry___healthy",
    24: "Soybean___healthy",
    25: "Squash___Powdery_mildew",
    26: "Strawberry___Leaf_scorch",
    27: "Strawberry___healthy",
    28: "Tomato___Bacterial_spot",
    29: "Tomato___Early_blight",
    30: "Tomato___Late_blight",
    31: "Tomato___Leaf_Mold",
    32: "Tomato___Septoria_leaf_spot",
    33: "Tomato___Spider_mites Two-spotted_spider_mite",
    34: "Tomato___Target_Spot",
    35: "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    36: "Tomato___Tomato_mosaic_virus",
    37: "Tomato___healthy",
}


def normalize_label(label: str) -> str:
    if label.isdigit():
        return IDX_TO_DISEASE.get(int(label), label)
    return label


class Predictor:
    def __init__(self, model_path: Path, metadata_path: Path):
        self.device = torch.device("cpu")

        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        self.img_size = int(metadata.get("args", {}).get("img_size", 160))
        self.class_to_idx = metadata.get("class_to_idx", {})
        self.idx_to_class = {v: normalize_label(k) for k, v in self.class_to_idx.items()}

        checkpoint = torch.load(model_path, map_location=self.device)
        num_classes = len(checkpoint.get("class_to_idx", self.class_to_idx))

        self.model = models.resnet18(weights=None)
        self.model.fc = torch.nn.Linear(self.model.fc.in_features, num_classes)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        self.transform = transforms.Compose(
            [
                transforms.Resize(int(self.img_size * 1.14)),
                transforms.CenterCrop(self.img_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def predict(self, image: Image.Image, top_k: int = 3):
        x = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(x)
            probs = torch.softmax(logits, dim=1)[0]

        top = torch.topk(probs, k=min(top_k, probs.shape[0]))
        preds = []
        for score, idx in zip(top.values.tolist(), top.indices.tolist()):
            label = self.idx_to_class.get(idx, str(idx))
            preds.append({"label": label, "score": float(score)})
        return preds


BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = BASE_DIR / "outputs" / "pv_classifier_baseline" / "best_model.pt"
DEFAULT_META = BASE_DIR / "outputs" / "pv_classifier_baseline" / "metadata.json"

MODEL_PATH = Path(os.getenv("PV_MODEL_PATH", str(DEFAULT_MODEL)))
METADATA_PATH = Path(os.getenv("PV_METADATA_PATH", str(DEFAULT_META)))

if not MODEL_PATH.exists() or not METADATA_PATH.exists():
    raise FileNotFoundError(
        "Model or metadata not found. Set PV_MODEL_PATH and PV_METADATA_PATH env vars to valid paths."
    )

predictor = Predictor(model_path=MODEL_PATH, metadata_path=METADATA_PATH)
app = Flask(__name__)


@app.route("/", methods=["GET", "POST"])
def index():
    predictions = None
    error = None

    if request.method == "POST":
        if "image" not in request.files:
            error = "No file was uploaded."
        else:
            file = request.files["image"]
            if not file or file.filename == "":
                error = "Please choose an image file."
            else:
                try:
                    image = Image.open(file.stream)
                    predictions = predictor.predict(image, top_k=3)
                except Exception as exc:
                    error = f"Prediction failed: {exc}"

    return render_template("index.html", predictions=predictions, error=error)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    if "image" not in request.files:
        return jsonify({"error": "No file uploaded. Use form-data key 'image'."}), 400

    file = request.files["image"]
    if not file or file.filename == "":
        return jsonify({"error": "Empty filename."}), 400

    try:
        image = Image.open(file.stream)
        predictions = predictor.predict(image, top_k=3)
        return jsonify(
            {
                "predictions": predictions,
                "top_prediction": predictions[0] if predictions else None,
                "model_path": str(MODEL_PATH),
            }
        )
    except Exception as exc:
        return jsonify({"error": f"Prediction failed: {exc}"}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860, debug=False)
