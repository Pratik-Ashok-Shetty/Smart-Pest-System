from PIL import Image
import os

DATASET_DIR    = r"C:\Users\PRATIK SHETTY\Desktop\smart_pest_system\ml_model\dataset"
CLASSES_TO_USE = ["Aphid", "Whitefly", "Healthy"]

removed = 0
checked = 0

for cls in CLASSES_TO_USE:
    folder = os.path.join(DATASET_DIR, cls)
    print(f"\nChecking {cls}/ ...")
    for fname in os.listdir(folder):
        fpath = os.path.join(folder, fname)
        checked += 1
        try:
            img = Image.open(fpath)
            img.verify()           # catches totally corrupt files
            img = Image.open(fpath)
            img = img.convert("RGB")
            img = img.resize((224, 224))  # catches broken data stream files
            img.close()
        except Exception as e:
            print(f"  Removing: {fname} → {e}")
            os.remove(fpath)
            removed += 1

print(f"\nDone! Checked {checked} images. Removed {removed} corrupt files.")
print("Now run: python train_model.py")