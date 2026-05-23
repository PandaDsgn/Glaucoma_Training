import glob
import os

import numpy as np
import tensorflow as tf
from PIL import Image

MODEL_PATH = "optic_disc_unet.keras"
INPUT_DIR = "Full_Dataset_Uncropped/"
OUTPUT_DIR = "Full_Dataset_Cropped/"

for class_name in ["positive", "negative"]:
    os.makedirs(os.path.join(OUTPUT_DIR, class_name), exist_ok=True)

print("🧠 Loading U-Net AI Surgeon...")
model = tf.keras.models.load_model(MODEL_PATH)
print("✅ U-Net loaded. Initiating Pure Numpy Cropping Protocol (Zero OpenCV)...\n")


def crop_without_opencv(img_path, save_path):
    try:
        img = Image.open(img_path).convert("RGB")
    except Exception:
        return False

    # === 1. DESTROY LETTERBOX (Pure Numpy) ===
    # Convert to grayscale array to find the dark edges
    gray_array = np.array(img.convert("L"))

    # Find all rows and columns that have at least some brightness (> 15)
    valid_rows = np.any(gray_array > 15, axis=1)
    valid_cols = np.any(gray_array > 15, axis=0)

    # If the image is somehow totally black, fallback
    if not np.any(valid_rows) or not np.any(valid_cols):
        ymin, ymax, xmin, xmax = 0, gray_array.shape[0], 0, gray_array.shape[1]
    else:
        ymin, ymax = np.where(valid_rows)[0][[0, -1]]
        xmin, xmax = np.where(valid_cols)[0][[0, -1]]

    # Crop the letterbox using Pillow
    clean_eye = img.crop((xmin, ymin, xmax, ymax))
    orig_w, orig_h = clean_eye.size

    if orig_w == 0 or orig_h == 0:
        return False

    # === 2. PREDICT MASK ===
    img_resized = clean_eye.resize((256, 256))
    img_array = np.array(img_resized) / 255.0
    img_input = np.expand_dims(img_array, axis=0)

    # Grab the 2D probability array from the AI
    pred_mask = model.predict(img_input, verbose=0)[0, :, :, 0]

    # === 3. FIND THE DISC (Pure Math Center of Mass) ===
    # The AI outputs ~1.0 for the background, and ~0.0 to ~0.5 for the disc/cup.
    # We invert it so the disc becomes the "heaviest" part of the array (closer to 1.0)
    weight_mask = 1.0 - pred_mask

    # Pure Numpy Corner Killer: Create a circular distance grid and zero out the edges
    Y, X = np.ogrid[:256, :256]
    dist_from_center = np.sqrt((X - 128) ** 2 + (Y - 128) ** 2)
    weight_mask[dist_from_center > 115] = 0

    # Wipe out any light gray noise/hallucinations so they don't drag the average
    weight_mask[weight_mask < 0.5] = 0

    # Calculate Center of Mass
    total_mass = np.sum(weight_mask)
    if total_mass == 0:
        cx_mask, cy_mask = 128, 128  # Failsafe to dead center
    else:
        # Multiply the weights by the coordinates to find the center of gravity
        cy_mask = int(np.sum(weight_mask * Y) / total_mass)
        cx_mask = int(np.sum(weight_mask * X) / total_mass)

    # === 4. SURGICAL CROP ===
    scale_x = orig_w / 256.0
    scale_y = orig_h / 256.0

    cx_orig = int(cx_mask * scale_x)
    cy_orig = int(cy_mask * scale_y)

    crop_size = int(max(orig_h, orig_w) * 0.35)
    half_crop = crop_size // 2

    # Calculate exact box coordinates
    left = max(0, cx_orig - half_crop)
    top = max(0, cy_orig - half_crop)
    right = min(orig_w, cx_orig + half_crop)
    bottom = min(orig_h, cy_orig + half_crop)

    # Execute crop and standardize size
    cropped_eye = clean_eye.crop((left, top, right, bottom))
    final_img = cropped_eye.resize((224, 224))

    final_img.save(save_path)
    return True


print("🔪 Initiating OpenCV-Free Cropping Pipeline...")
total_cropped = 0

for class_name in ["positive", "negative"]:
    input_folder = os.path.join(INPUT_DIR, class_name)
    output_folder = os.path.join(OUTPUT_DIR, class_name)

    image_files = glob.glob(os.path.join(input_folder, "*.*"))
    print(f"   ↳ Processing {len(image_files)} '{class_name}' images...")

    for img_path in image_files:
        file_name = os.path.basename(img_path)
        save_path = os.path.join(output_folder, file_name)

        # === THE ACRIMA BYPASS ===
        if "ACRIMA" in file_name.upper():
            try:
                img = Image.open(img_path).convert("RGB")
                final_img = img.resize((224, 224))
                final_img.save(save_path)
                total_cropped += 1
            except Exception:
                pass
            continue

        # For G1020 and REFUGE2
        if crop_without_opencv(img_path, save_path):
            total_cropped += 1

print(
    f"\n✅ Pipeline Complete! {total_cropped} pure biological samples saved to '{OUTPUT_DIR}'."
)
