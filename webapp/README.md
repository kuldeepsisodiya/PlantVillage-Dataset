# PlantVillage Web Inference

This web app serves your trained model and predicts plant disease from an uploaded image.

## 1) Install dependencies

```bash
pip install -r webapp/requirements.txt
```

## 2) Run the app

```bash
python webapp/app.py
```

Open: http://localhost:7860

## 2b) API endpoint for integrations

POST an image to:

http://localhost:7860/api/predict

Example:

```bash
curl -X POST -F "image=@/path/to/leaf.jpg" http://localhost:7860/api/predict
```

Response contains top-3 predictions and confidence.

## 3) Optional: use custom model paths

```bash
export PV_MODEL_PATH="/absolute/path/to/best_model.pt"
export PV_METADATA_PATH="/absolute/path/to/metadata.json"
python webapp/app.py
```

## Notes

- By default it uses:
  - `outputs/pv_classifier_baseline/best_model.pt`
  - `outputs/pv_classifier_baseline/metadata.json`
- It returns top-3 predictions with confidence scores.
- You can connect this endpoint from other tools (for example, Roboflow Workflows HTTP request step).
