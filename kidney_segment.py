import cv2
import numpy as np
from tensorflow.keras.models import load_model

model = load_model("kidney_unet.h5")

def segment_kidney(image):
    h, w = image.shape[:2]

    img = cv2.resize(image, (256,256))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = gray / 255.0
    gray = np.expand_dims(gray, axis=(0,-1))

    mask = model.predict(gray)[0,:,:,0]
    mask = (mask > 0.5).astype(np.uint8) * 255

    mask = cv2.resize(mask, (w, h))
    return mask
