import cv2
import os

IMG_DIR = r"C:\Users\HP\OneDrive\Desktop\renal_app\Kindey Stone Dataset\images\train"
LBL_DIR = r"C:\Users\HP\OneDrive\Desktop\renal_app\Kindey Stone Dataset\labels\train"
OUT_DIR = r"C:\Users\HP\OneDrive\Desktop\renal_app\label_check_output"

os.makedirs(OUT_DIR, exist_ok=True)

saved = 0

for img_name in os.listdir(IMG_DIR):
    if saved >= 10:
        break

    img_path = os.path.join(IMG_DIR, img_name)
    label_path = os.path.join(
        LBL_DIR,
        os.path.splitext(img_name)[0] + ".txt"
    )

    img = cv2.imread(img_path)
    if img is None:
        continue

    h, w, _ = img.shape

    if os.path.exists(label_path):
        with open(label_path) as f:
            for line in f:
                cls, xc, yc, bw, bh = map(float, line.split())

                x1 = int((xc - bw / 2) * w)
                y1 = int((yc - bh / 2) * h)
                x2 = int((xc + bw / 2) * w)
                y2 = int((yc + bh / 2) * h)

                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    img,
                    "Kidney Stone",
                    (x1, max(y1 - 5, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

    cv2.imwrite(os.path.join(OUT_DIR, img_name), img)
    saved += 1

print("✅ Label check images SAVED successfully")
print("📁 Output folder:", OUT_DIR)
