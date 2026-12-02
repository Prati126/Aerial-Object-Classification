from pathlib import Path
import tensorflow as tf
import numpy as np
from sklearn.metrics import classification_report

# Paths
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "dataset" / "classification_dataset"
MODEL_PATH = ROOT / "models" / "mobilenetv2.keras"
NEW_MODEL_PATH = ROOT / "models" / "mobilenetv2_finetuned.keras"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10

print("Loading existing MobileNetV2 model...")

# Load existing trained model
model = tf.keras.models.load_model(
    MODEL_PATH, compile=False
)

# Load datasets
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA / "train",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    seed=42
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

# Find MobileNetV2 base model
base_model = next(
    layer for layer in model.layers
    if isinstance(layer, tf.keras.Model)
    and "mobilenetv2" in layer.name.lower()
)

# Unfreeze last 30 layers
base_model.trainable = True

for layer in base_model.layers[:-30]:
    layer.trainable = False

# Keep BatchNormalization layers frozen
for layer in base_model.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

print("Trainable layers:", sum(
    layer.trainable for layer in base_model.layers
))

# Compile with a low learning rate
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Callbacks
callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.2,
        patience=2,
        min_lr=1e-7
    )
]

print("\nStarting Fine-Tuning...")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)

# Save separately - preserve original model
model.save(NEW_MODEL_PATH)

# Evaluate on test dataset
test_loss, test_acc = model.evaluate(test_ds)

y_true = np.concatenate([
    y.numpy() for x, y in test_ds
])

y_prob = model.predict(test_ds)
y_pred = np.argmax(y_prob, axis=1)

print("\nFine-Tuned Classification Report:")
print(classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    zero_division=0
))

print("\n========== FINAL RESULT ==========")
print(f"Fine-Tuned Test Accuracy: {test_acc * 100:.2f}%")
print("New model saved at:", NEW_MODEL_PATH)
print("FINE-TUNING COMPLETE!")