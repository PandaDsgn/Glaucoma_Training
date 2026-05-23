import os
import random
import shutil

SOURCE_DIR = "Full_Dataset_Cropped/"
FINAL_DIR = "Model_Ready_Dataset/"

FOLDERS = ["train/positive", "train/negative", "test/positive", "test/negative"]

print("Starting\n")

for folder in FOLDERS:
    os.makedirs(os.path.join(FINAL_DIR, folder), exist_ok=True)


def split_data(class_name):
    source_folder = os.path.join(SOURCE_DIR, class_name)

    images = [
        f
        for f in os.listdir(source_folder)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ]

    if not images:
        print(f" No images found in {source_folder}!")
        return

    random.seed(42)
    random.shuffle(images)

    split_index = int(len(images) * 0.8)
    train_images = images[:split_index]
    test_images = images[split_index:]

    for img in train_images:
        src = os.path.join(source_folder, img)
        dst = os.path.join(FINAL_DIR, f"train/{class_name}", img)
        shutil.copy(src, dst)

    for img in test_images:
        src = os.path.join(source_folder, img)
        dst = os.path.join(FINAL_DIR, f"test/{class_name}", img)
        shutil.copy(src, dst)

    print(
        f"✅ {class_name.upper()}: {len(train_images)} Train | {len(test_images)} Test"
    )


split_data("positive")
split_data("negative")

print("Complete")
