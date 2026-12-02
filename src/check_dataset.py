from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "dataset"

print("\n===== AERIAL DATASET CHECK =====")

# Classification dataset
for folder in DATASET.iterdir():
    if folder.is_dir() and "classification" in folder.name.lower():
        print("\nCLASSIFICATION DATASET:", folder.name)

        for split in ["train", "valid", "test"]:
            split_path = folder / split

            if split_path.exists():
                print(f"\n{split.upper()}")

                for category in ["bird", "drone"]:
                    category_path = split_path / category

                    if category_path.exists():
                        images = [
                            f for f in category_path.iterdir()
                            if f.suffix.lower() in
                            [".jpg", ".jpeg", ".png", ".webp"]
                        ]
                        print(category, ":", len(images), "images")
                    else:
                        print(category, ": folder not found")

# Object detection dataset
for folder in DATASET.iterdir():
    if folder.is_dir() and "object" in folder.name.lower():
        print("\nOBJECT DETECTION DATASET:", folder.name)

        for split in ["train", "valid", "test"]:
            image_dir = folder / split / "images"
            label_dir = folder / split / "labels"

            if image_dir.exists():
                images = list(image_dir.glob("*"))
                labels = list(label_dir.glob("*.txt")) if label_dir.exists() else []
                print(split, "images:", len(images), "| labels:", len(labels))

        yaml_file = folder / "data.yaml"
        print("data.yaml exists:", yaml_file.exists())

print("\n===== DATASET CHECK COMPLETE =====")