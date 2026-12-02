from pathlib import Path
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

# Paths
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "dataset" / "classification_dataset"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"

MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 5
SEED = 42

print("TensorFlow:", tf.__version__)
print("Loading dataset...")

# Load datasets
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA / "train",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    seed=SEED
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA / "valid",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    DATA / "test",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

class_names = train_ds.class_names
print("Classes:", class_names)

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)
test_ds = test_ds.prefetch(AUTOTUNE)

# Data augmentation
augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1)
])

# --------------------------------
# MODEL 1: CUSTOM CNN
# --------------------------------
print("\nTraining Custom CNN...")

cnn = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(224, 224, 3)),
    augmentation,
    tf.keras.layers.Rescaling(1./255),

    tf.keras.layers.Conv2D(32, 3, activation="relu"),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(64, 3, activation="relu"),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(128, 3, activation="relu"),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.4),
    tf.keras.layers.Dense(len(class_names), activation="softmax")
])

cnn.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

cnn_history = cnn.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS
)

cnn.save(MODEL_DIR / "custom_cnn.keras")
cnn_test_loss, cnn_test_acc = cnn.evaluate(test_ds)

# --------------------------------
# MODEL 2: MOBILENETV2
# --------------------------------
print("\nLoading MobileNetV2...")

try:
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet"
    )
    print("ImageNet pretrained weights loaded.")
except Exception as e:
    print("Pretrained weights unavailable:", e)
    print("Using MobileNetV2 without pretrained weights.")
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights=None
    )

base_model.trainable = False

inputs = tf.keras.Input(shape=(224, 224, 3))
x = augmentation(inputs)
x = tf.keras.layers.Rescaling(scale=1./127.5, offset=-1)(x)
x = base_model(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.3)(x)
outputs = tf.keras.layers.Dense(
    len(class_names), activation="softmax"
)(x)

mobilenet = tf.keras.Model(inputs, outputs)

mobilenet.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

mobile_history = mobilenet.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS
)

mobilenet.save(MODEL_DIR / "mobilenetv2.keras")
mobile_test_loss, mobile_test_acc = mobilenet.evaluate(test_ds)

# --------------------------------
# EVALUATION
# --------------------------------
def evaluate_model(model, name):
    y_true = np.concatenate([y.numpy() for x, y in test_ds])
    y_prob = model.predict(test_ds)
    y_pred = np.argmax(y_prob, axis=1)

    print(f"\n{name} Classification Report")
    print(classification_report(
        y_true, y_pred,
        target_names=class_names,
        zero_division=0
    ))

    cm = confusion_matrix(y_true, y_pred)
    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )
    display.plot(cmap="Blues")
    plt.title(f"{name} Confusion Matrix")
    plt.savefig(OUTPUT_DIR / f"{name}_confusion_matrix.png")
    plt.close()

evaluate_model(cnn, "Custom_CNN")
evaluate_model(mobilenet, "MobileNetV2")

# --------------------------------
# ACCURACY AND LOSS GRAPHS
# --------------------------------
def save_history(history, name):
    plt.figure()
    plt.plot(history.history["accuracy"], label="Training Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
    plt.title(name + " Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.savefig(OUTPUT_DIR / f"{name}_accuracy.png")
    plt.close()

    plt.figure()
    plt.plot(history.history["loss"], label="Training Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.title(name + " Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.savefig(OUTPUT_DIR / f"{name}_loss.png")
    plt.close()

save_history(cnn_history, "Custom_CNN")
save_history(mobile_history, "MobileNetV2")

# Final comparison
print("\n========== FINAL RESULTS ==========")
print(f"Custom CNN Test Accuracy: {cnn_test_acc * 100:.2f}%")
print(f"MobileNetV2 Test Accuracy: {mobile_test_acc * 100:.2f}%")

print("\nModels saved in:", MODEL_DIR)
print("Graphs saved in:", OUTPUT_DIR)
print("CLASSIFICATION TRAINING COMPLETE!")