import glob
import os

import cv2
import numpy as np
import tensorflow as tf

MODEL_PATH = "optic_disc_unet.keras"
BAD_CROPS_DIR = "Bad_Crops/"
UNCROPPED_SOURCE_DIR = "Full_Dataset_Uncropped/"
OUTPUT_DIR = "Fix_Crop/"

# Setup directories
for class_name in ["positive", "negative"]:
    os.makedirs(os.path.join(OUTPUT_DIR, class_name), exist_ok=True)

print("🧠 Loading U-Net AI Surgeon...")
model = tf.keras.models.load_model(MODEL_PATH)
print("✅ U-Net loaded. Initiating Source-Referenced Rescue Mission...\n")


def rescue_shape_crop(source_img_path, save_path):
    raw_img = cv2.imread(source_img_path)
    if raw_img is None:
        return False

    # === DESTROY LETTERBOX ===
    gray_full = cv2.cvtColor(raw_img, cv2.COLOR_BGR2GRAY)
    _, mask_eye = cv2.threshold(gray_full, 15, 255, cv2.THRESH_BINARY)
    eye_contours, _ = cv2.findContours(
        mask_eye, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if eye_contours:
        c = max(eye_contours, key=cv2.contourArea)
        ex, ey, ew, eh = cv2.boundingRect(c)
        orig_img = raw_img[ey : ey + eh, ex : ex + ew]
    else:
        orig_img = raw_img

    orig_h, orig_w = orig_img.shape[:2]
    if orig_h == 0 or orig_w == 0:
        return False

    # === PREDICT MASK ===
    img_rgb = cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (256, 256))
    img_input = np.expand_dims(img_resized / 255.0, axis=0)

    pred_mask = model.predict(img_input, verbose=0)[0]
    mask_binary = (pred_mask < 0.5).astype(np.uint8) * 255

    # === CORNER KILLER ===
    corner_killer = np.zeros((256, 256), dtype=np.uint8)
    cv2.circle(corner_killer, (128, 128), 110, 255, -1)
    mask_binary = cv2.bitwise_and(mask_binary, corner_killer)

    # === AGGRESSIVE SHAPE FILTER ===
    contours, _ = cv2.findContours(
        mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    valid_blobs = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        perimeter = cv2.arcLength(cnt, True)

        if perimeter == 0 or area < 100:
            continue

        circularity = 4 * np.pi * (area / (perimeter * perimeter))
        if circularity > 0.35:
            valid_blobs.append(cnt)

    if not valid_blobs:
        cx_mask, cy_mask = 128, 128
    else:
        best_blob = max(valid_blobs, key=cv2.contourArea)
        M = cv2.moments(best_blob)
        if M["m00"] != 0:
            cx_mask = int(M["m10"] / M["m00"])
            cy_mask = int(M["m01"] / M["m00"])
        else:
            cx_mask, cy_mask = 128, 128

    # === SURGICAL SLICE ===
    scale_x = orig_w / 256.0
    scale_y = orig_h / 256.0

    cx_orig = int(cx_mask * scale_x)
    cy_orig = int(cy_mask * scale_y)

    crop_size = int(max(orig_h, orig_w) * 0.35)
    half_crop = crop_size // 2

    x1 = max(0, cx_orig - half_crop)
    y1 = max(0, cy_orig - half_crop)
    x2 = min(orig_w, cx_orig + half_crop)
    y2 = min(orig_h, cy_orig + half_crop)

    cropped_eye = orig_img[y1:y2, x1:x2]

    if cropped_eye.shape[0] == 0 or cropped_eye.shape[1] == 0:
        final_img = cv2.resize(orig_img, (224, 224))
    else:
        final_img = cv2.resize(cropped_eye, (224, 224))

    cv2.imwrite(save_path, final_img)
    return True


rescued_count = 0
total_files = 0

for class_name in ["positive", "negative"]:
    bad_folder = os.path.join(BAD_CROPS_DIR, class_name)

    if not os.path.exists(bad_folder):
        continue

    # 1. Read the hit list from Bad_Crops
    bad_files = glob.glob(os.path.join(bad_folder, "*.*"))
    total_files += len(bad_files)

    for bad_path in bad_files:
        file_name = os.path.basename(bad_path)

        # 2. Point to the true original file
        source_img_path = os.path.join(UNCROPPED_SOURCE_DIR, class_name, file_name)
        save_path = os.path.join(OUTPUT_DIR, class_name, file_name)

        if not os.path.exists(source_img_path):
            print(f"   ↳ ❌ Source missing: {source_img_path}")
            continue

        # 3. Execute rescue on the original
        if rescue_shape_crop(source_img_path, save_path):
            print(f"   ↳ 🎯 Rescued from source: {file_name}")
            rescued_count += 1

print(
    f"\n✅ Rescue Mission Complete! {rescued_count}/{total_files} files reworked and saved to '{OUTPUT_DIR}'."
)
