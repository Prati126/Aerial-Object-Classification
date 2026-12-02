from pathlib import Path
import shutil
import yaml
import torch
from ultralytics import YOLO

# Project paths
ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"

MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

print("===== YOLOv8 OBJECT DETECTION =====")

# 1. Automatically find data.yaml
yaml_files = list(DATASET_DIR.rglob("data.yaml"))

DATA_ROOT = None

for file in yaml_files:
    parent = file.parent
    if (parent / "train" / "images").exists():
        DATA_ROOT = parent
        YAML_FILE = file
        break

if DATA_ROOT is None:
    raise FileNotFoundError(
        "Could not find data.yaml with train/images. Check dataset folders."
    )

print("Dataset found:", DATA_ROOT)

# 2. Check dataset folders
train_images = DATA_ROOT / "train" / "images"

val_images = DATA_ROOT / "valid" / "images"
if not val_images.exists():
    val_images = DATA_ROOT / "val" / "images"

test_images = DATA_ROOT / "test" / "images"

if not train_images.exists():
    raise FileNotFoundError("Training images folder missing!")

if not val_images.exists():
    raise FileNotFoundError("Validation images folder missing!")

if not (DATA_ROOT / "train" / "labels").exists():
    raise FileNotFoundError("Training labels folder missing!")

if not (val_images.parent / "labels").exists():
    raise FileNotFoundError("Validation labels folder missing!")

# 3. Read original data.yaml
with open(YAML_FILE, "r", encoding="utf-8") as f:
    original_data = yaml.safe_load(f)

names = original_data.get("names")

if isinstance(names, dict):
    names = [names[k] for k in sorted(names, key=lambda x: int(x))]

if not names:
    raise ValueError("Class names are missing in data.yaml!")

print("Classes:", names)

# 4. Create corrected YAML with absolute paths
data_config = {
    "path": str(DATA_ROOT.resolve()),
    "train": str(train_images.resolve()),
    "val": str(val_images.resolve()),
    "names": names,
    "nc": len(names)
}

if test_images.exists():
    data_config["test"] = str(test_images.resolve())

CONFIG_FILE = OUTPUT_DIR / "yolo_data.yaml"

with open(CONFIG_FILE, "w", encoding="utf-8") as f:
    yaml.safe_dump(data_config, f, sort_keys=False)

print("Dataset configuration ready!")

# 5. Select CPU or GPU
device = 0 if torch.cuda.is_available() else "cpu"
print("Training device:", device)

# 6. Load YOLOv8 Nano pretrained model
print("\nLoading YOLOv8 Nano...")
model = YOLO("yolov8n.pt")

# 7. Train model
print("\nStarting YOLOv8 training...")

results = model.train(
    data=str(CONFIG_FILE),
    epochs=15,
    imgsz=416,
    batch=8,
    patience=5,
    device=device,
    workers=0,
    project=str(OUTPUT_DIR / "yolo"),
    name="aerial_detection",
    exist_ok=True,
    plots=True,
    save=True,
    verbose=True
)

# 8. Save best model
best_model = (
    OUTPUT_DIR / "yolo" / "aerial_detection" / "weights" / "best.pt"
)

if not best_model.exists():
    raise FileNotFoundError("Best YOLO model was not created!")

final_model = MODEL_DIR / "best_yolov8.pt"
shutil.copy2(best_model, final_model)

print("\nBest model saved:", final_model)

# 9. Evaluate on test dataset
if test_images.exists():
    print("\nEvaluating on TEST dataset...")

    test_results = model.val(
        data=str(CONFIG_FILE),
        split="test",
        imgsz=416,
        batch=8,
        device=device,
        workers=0,
        plots=True,
        project=str(OUTPUT_DIR / "yolo"),
        name="test_evaluation"
    )

    print("\n===== TEST RESULTS =====")
    print("Precision:", round(test_results.box.mp, 4))
    print("Recall:", round(test_results.box.mr, 4))
    print("mAP50:", round(test_results.box.map50, 4))
    print("mAP50-95:", round(test_results.box.map, 4))
else:
    print("Test images not found. Test evaluation skipped.")

print("\n===== YOLOv8 TRAINING COMPLETE =====")
print("Best model:", final_model)
print("Training outputs:", OUTPUT_DIR / "yolo")