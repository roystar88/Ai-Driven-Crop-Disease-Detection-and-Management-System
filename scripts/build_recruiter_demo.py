"""Generate the public sample gallery from the checked-in CropSense model."""

import json
from pathlib import Path
from urllib.parse import unquote
from urllib.request import urlopen

import numpy as np
from PIL import Image
from tensorflow import keras

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "dist"
DATASET = "https://github.com/spMohanty/PlantVillage-Dataset"
RAW = "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/raw/color"
SAMPLES = [
    ("Tomato leaf A", "Tomato___healthy/000146ff-92a4-4db6-90ad-8fce2ae4fddd___GH_HL%20Leaf%20259.1.JPG"),
    ("Tomato leaf B", "Tomato___Early_blight/0012b9d2-2130-4a06-a834-b1f3af34f57e___RS_Erly.B%208389.JPG"),
    ("Potato leaf", "Potato___Late_blight/0051e5e8-d1c4-4a84-bf3a-a426cdad6285___RS_LB%204640.JPG"),
]


def main():
    photos = OUTPUT / "samples"
    photos.mkdir(parents=True, exist_ok=True)
    model = keras.models.load_model(ROOT / "model/best_plant_disease_model.keras", compile=False)
    labels = (ROOT / "model/class_names.txt").read_text(encoding="utf-8").splitlines()
    results = []

    for index, (name, path) in enumerate(SAMPLES, start=1):
        photo = photos / f"leaf-{index}.jpg"
        with urlopen(f"{RAW}/{path}", timeout=45) as response:
            photo.write_bytes(response.read())

        with Image.open(photo) as source:
            image = source.convert("RGB").resize((128, 128))
        pixels = np.asarray(image, dtype=np.float32) / 255.0
        scores = np.asarray(model(pixels[None], training=False))[0]
        if len(scores) != len(labels) or not np.isfinite(scores).all() or not np.isclose(scores.sum(), 1.0):
            raise ValueError("Model output does not match the expected class probabilities")

        top = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:3]
        results.append({
            "name": name,
            "image": f"samples/{photo.name}",
            "source": f"{DATASET}/blob/master/raw/color/{path}",
            "dataset_label": unquote(path.split("/", 1)[0]),
            "predictions": [{"label": labels[i], "score": float(scores[i])} for i in top],
        })
        print(f"{name}: {labels[top[0]]} ({scores[top[0]]:.1%})")

    (OUTPUT / "samples.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
