#!/usr/bin/env python3
from pathlib import Path

from app import predictor
from PIL import Image


def main() -> None:
    sample = sorted(Path("data_distribution_for_SVM/test").glob("*/*"))[0]
    image = Image.open(sample)
    preds = predictor.predict(image, top_k=3)
    print(f"sample={sample}")
    for i, p in enumerate(preds, start=1):
        print(f"{i}. {p['label']} -> {p['score']:.4f}")


if __name__ == "__main__":
    main()
