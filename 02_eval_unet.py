import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

MODEL_PATH = "optic_disc_unet.keras"
TEST_IMAGE_DIR = "REFUGE2/test/images/"
TEST_MASK_DIR = "REFUGE2/test/masks/"
IMG_SIZE = 256

print("Loading U-Net model...")
model = tf.keras.models.load_model(MODEL_PATH)


def get_prediction(img_path):
    img = cv2.imread(img_path)
    if img is None:
        return None, None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img_input = np.expand_dims(img_resized / 255.0, axis=0)

    pred = model.predict(img_input, verbose=0)[0]
    pred_binary = (pred > 0.5).astype(np.uint8) * 255
    return img_resized, pred_binary


sample_files = [f for f in os.listdir(TEST_IMAGE_DIR) if f.endswith(".jpg")][:3]

plt.figure(figsize=(15, 10))

for i, filename in enumerate(sample_files):
    img_path = os.path.join(TEST_IMAGE_DIR, filename)
    mask_path = os.path.join(TEST_MASK_DIR, filename.replace(".jpg", ".bmp"))

    raw_img, ai_mask = get_prediction(img_path)

    if raw_img is None:
        print(f"Skipping {filename}: Could not read image.")
        continue

    if os.path.exists(mask_path):
        real_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if real_mask is not None:
            real_mask = cv2.resize(real_mask, (IMG_SIZE, IMG_SIZE))
            mask_title = "Doctor's Mask (Ground Truth)"
        else:
            real_mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
            mask_title = "Mask Found but Unreadable"
    else:
        real_mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
        mask_title = "Mask Not Found (Hidden Test Label)"

    plt.subplot(3, 3, i * 3 + 1)
    plt.imshow(raw_img)
    plt.title(f"Original: {filename}")
    plt.axis("off")

    plt.subplot(3, 3, i * 3 + 2)
    plt.imshow(real_mask, cmap="gray")
    plt.title(mask_title)
    plt.axis("off")

    plt.subplot(3, 3, i * 3 + 3)
    plt.imshow(ai_mask, cmap="gray")
    plt.title("AI Predicted Mask")
    plt.axis("off")

plt.tight_layout()
plt.show()
