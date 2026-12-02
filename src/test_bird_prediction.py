from pathlib import Path
import tensorflow as tf
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "models" / "mobilenetv2_finetuned.keras"
TEST_DIR = ROOT / "dataset" / "classification_dataset" / "test"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

print("Loading Fine-Tuned MobileNetV2...")

model = tf.keras.models.load_model(
    MODEL_PATH, compile=False
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

class_names = test_ds.class_names

print("\nClass names:", class_names)
print("\nTesting predictions...\n")

correct = 0
total = 0

for images, labels in test_ds:
    

    predictions = model.predict(images, verbose=0)

    predicted_classes = np.argmax(predictions, axis=1)

    for i in range(len(labels)):
        actual = class_names[int(labels[i])]
        predicted = class_names[int(predicted_classes[i])]

        total += 1

        if actual == predicted:
            correct += 1

        print(
            f"Actual: {actual:6} | "
            f"Predicted: {predicted:6} | "
            f"{np.max(predictions[i]) * 100:.2f}%"
        )

print("\n========== FINAL RESULT ==========")
print(f"Correct: {correct}/{total}")
print(f"Accuracy: {correct / total * 100:.2f}%")