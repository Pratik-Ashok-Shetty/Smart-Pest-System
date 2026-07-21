"""
Smart Pest Detection - ML Model Training
5 Class Version:
  - Aphid
  - Whitefly  
  - Healthy
  - Tomato_Blight
  - Fall_Armyworm
"""

import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import matplotlib.pyplot as plt
from PIL import Image

# ─────────────────────────────────────────────
#  Configuration
# ─────────────────────────────────────────────
DATASET_DIR     = r"C:\Users\PRATIK SHETTY\Desktop\smart_pest_system\ml_model\dataset"
MODEL_SAVE_DIR  = r"C:\Users\PRATIK SHETTY\Desktop\smart_pest_system\ml_model"
CLASSES_TO_USE  = ["Aphid", "Whitefly", "Healthy", "Tomato_Blight", "Fall_Armyworm"]
IMG_SIZE        = (224, 224)
BATCH_SIZE      = 16
EPOCHS_FREEZE   = 10
EPOCHS_FINETUNE = 10
LEARNING_RATE   = 0.001

# ─────────────────────────────────────────────
#  Step 0: Clean Corrupt Images
# ─────────────────────────────────────────────
print("=" * 50)
print("Step 0: Cleaning Corrupt Images")
print("=" * 50)

removed = 0
for cls in CLASSES_TO_USE:
    folder = os.path.join(DATASET_DIR, cls)
    if not os.path.exists(folder):
        print(f"WARNING: Folder not found: {folder}")
        continue
    print(f"  Checking {cls}/ ...")
    for fname in os.listdir(folder):
        fpath = os.path.join(folder, fname)
        try:
            img = Image.open(fpath)
            img.verify()
            img = Image.open(fpath)
            img = img.convert("RGB")
            img = img.resize((224, 224))
            img.close()
        except Exception as e:
            os.remove(fpath)
            removed += 1
            print(f"    Removed corrupt: {fname}")

print(f"Cleaning done. Removed {removed} corrupt images.\n")

# ─────────────────────────────────────────────
#  Step 1: Load Dataset
# ─────────────────────────────────────────────
print("=" * 50)
print("Step 1: Loading Dataset")
print("=" * 50)

train_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0,
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2],
    validation_split=0.2
)

val_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0,
    validation_split=0.2
)

train_generator = train_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    classes=CLASSES_TO_USE,
    subset='training',
    shuffle=True
)

val_generator = val_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    classes=CLASSES_TO_USE,
    subset='validation',
    shuffle=False
)

class_names = list(train_generator.class_indices.keys())
num_classes = len(class_names)
print(f"\nClasses found: {class_names}")
print(f"Training samples:   {train_generator.samples}")
print(f"Validation samples: {val_generator.samples}")

class_names_path = os.path.join(MODEL_SAVE_DIR, "class_names.json")
with open(class_names_path, "w") as f:
    json.dump(class_names, f, indent=2)
print(f"Saved class_names.json")

# ─────────────────────────────────────────────
#  Step 2: Build Model
# ─────────────────────────────────────────────
print("\n" + "=" * 50)
print("Step 2: Building MobileNetV2 Model")
print("=" * 50)

base_model = MobileNetV2(
    input_shape=(*IMG_SIZE, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False
print(f"Base model layers: {len(base_model.layers)}")
print("All base layers FROZEN for initial training")

inputs  = tf.keras.Input(shape=(*IMG_SIZE, 3))
x       = base_model(inputs, training=False)
x       = layers.GlobalAveragePooling2D()(x)
x       = layers.BatchNormalization()(x)
x       = layers.Dense(512, activation='relu')(x)
x       = layers.Dropout(0.4)(x)
x       = layers.Dense(256, activation='relu')(x)
x       = layers.Dropout(0.3)(x)
outputs = layers.Dense(num_classes, activation='softmax')(x)

model = models.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ─────────────────────────────────────────────
#  Step 3: Phase 1 Training (Frozen Base)
# ─────────────────────────────────────────────
print("\n" + "=" * 50)
print("Step 3: Phase 1 Training (Frozen Base)")
print("=" * 50)

phase1_path = os.path.join(MODEL_SAVE_DIR, "best_phase1.h5")

callbacks_phase1 = [
    EarlyStopping(patience=5, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(factor=0.5, patience=3, verbose=1),
    ModelCheckpoint(phase1_path, save_best_only=True, verbose=1)
]

history1 = model.fit(
    train_generator,
    epochs=EPOCHS_FREEZE,
    validation_data=val_generator,
    callbacks=callbacks_phase1,
    verbose=1
)

# ─────────────────────────────────────────────
#  Step 4: Phase 2 Fine-tuning
# ─────────────────────────────────────────────
print("\n" + "=" * 50)
print("Step 4: Phase 2 Fine-tuning")
print("=" * 50)

base_model.trainable = True
fine_tune_at = len(base_model.layers) - 30
for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

print(f"Unfroze last 30 layers (from layer {fine_tune_at})")

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE / 10),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

final_path = os.path.join(MODEL_SAVE_DIR, "pest_model.h5")

callbacks_phase2 = [
    EarlyStopping(patience=7, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(factor=0.5, patience=3, verbose=1),
    ModelCheckpoint(final_path, save_best_only=True, verbose=1)
]

history2 = model.fit(
    train_generator,
    epochs=EPOCHS_FINETUNE,
    validation_data=val_generator,
    callbacks=callbacks_phase2,
    verbose=1
)

# ─────────────────────────────────────────────
#  Step 5: Evaluate
# ─────────────────────────────────────────────
print("\n" + "=" * 50)
print("Step 5: Evaluation")
print("=" * 50)

val_loss, val_acc = model.evaluate(val_generator, verbose=1)
print(f"\nFinal Validation Loss:     {val_loss:.4f}")
print(f"Final Validation Accuracy: {val_acc * 100:.2f}%")

# ─────────────────────────────────────────────
#  Step 6: Save
# ─────────────────────────────────────────────
print("\n" + "=" * 50)
print("Step 6: Saving Model")
print("=" * 50)

model.save(final_path)
print(f"Saved: {final_path}")

tflite_path  = os.path.join(MODEL_SAVE_DIR, "pest_model.tflite")
converter    = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()
with open(tflite_path, "wb") as f:
    f.write(tflite_model)
print(f"Saved: {tflite_path}")

# ─────────────────────────────────────────────
#  Step 7: Plot
# ─────────────────────────────────────────────
def combine(h1, h2):
    c = {}
    for k in h1.history:
        c[k] = h1.history[k] + h2.history[k]
    return c

hist = combine(history1, history2)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(hist['accuracy'],     label='Train', color='blue')
axes[0].plot(hist['val_accuracy'], label='Val',   color='orange')
axes[0].axvline(x=len(history1.history['accuracy']), color='red', linestyle='--', label='Fine-tune')
axes[0].set_title('Model Accuracy'); axes[0].set_xlabel('Epoch'); axes[0].legend(); axes[0].grid(True, alpha=0.3)

axes[1].plot(hist['loss'],     label='Train', color='blue')
axes[1].plot(hist['val_loss'], label='Val',   color='orange')
axes[1].axvline(x=len(history1.history['loss']), color='red', linestyle='--', label='Fine-tune')
axes[1].set_title('Model Loss'); axes[1].set_xlabel('Epoch'); axes[1].legend(); axes[1].grid(True, alpha=0.3)

plt.tight_layout()
chart_path = os.path.join(MODEL_SAVE_DIR, "training_history.png")
plt.savefig(chart_path, dpi=150, bbox_inches='tight')
plt.show()

print("\n=== Training Complete! ===")
print(f"Accuracy: {val_acc * 100:.2f}%")
print(f"Classes:  {class_names}")
