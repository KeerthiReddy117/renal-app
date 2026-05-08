import os
import random
import shutil

# =========================
# ABSOLUTE DATASET PATH
# =========================
DATASET_PATH = r"C:\Users\HP\OneDrive\Desktop\renal_app\Kindey Stone Dataset"

source_dirs = [
    os.path.join(DATASET_PATH, "original", "stone"),
    os.path.join(DATASET_PATH, "augmented", "stone")
]

train_dir = os.path.join(DATASET_PATH, "images", "train")
val_dir   = os.path.join(DATASET_PATH, "images", "val")

# =========================
# CHECK PATHS
# =========================
for path in source_dirs:
    if not os.path.exists(path):
        print(f"❌ Path not found: {path}")
        exit()

# =========================
# CREATE OUTPUT FOLDERS
# =========================
os.makedirs(train_dir, exist_ok=True)
os.makedirs(val_dir, exist_ok=True)

# =========================
# COLLECT IMAGES
# =========================
all_images = []
for src in source_dirs:
    for img in os.listdir(src):
        if img.lower().endswith((".png", ".jpg", ".jpeg")):
            all_images.append(os.path.join(src, img))

if not all_images:
    print("❌ No images found in stone folders")
    exit()

# =========================
# SPLIT 80/20
# =========================
random.shuffle(all_images)
split = int(0.8 * len(all_images))

train_imgs = all_images[:split]
val_imgs = all_images[split:]

# =========================
# COPY IMAGES
# =========================
def copy_images(images, out_dir, start_idx):
    for i, img_path in enumerate(images):
        ext = os.path.splitext(img_path)[1]
        new_name = f"stone_{start_idx + i}{ext}"
        shutil.copy(img_path, os.path.join(out_dir, new_name))

copy_images(train_imgs, train_dir, 0)
copy_images(val_imgs, val_dir, len(train_imgs))

print("✅ YOLO images prepared successfully")
print(f"📁 Train images: {len(train_imgs)}")
print(f"📁 Validation images: {len(val_imgs)}")
