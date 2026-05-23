# 07_build_specialist_data.py
import os
import shutil

import numpy as np
import tensorflow as tf

TRIAGE_MODEL = "triage_model.keras"
TRAIN_DIR = "Model_Ready_Dataset/train"
SPEC_DIR = "Specialist_Dataset"
os.makedirs(os.path.join(SPEC_DIR, "positive"), exist_ok=True)
os.makedirs(os.path.join(SPEC_DIR, "negative"), exist_ok=True)

for img in os.listdir(os.path.join(TRAIN_DIR, "positive")):
    shutil.copy(
        os.path.join(TRAIN_DIR, "positive", img),
        os.path.join(SPEC_DIR, "positive", img),
    )

model = tf.keras.models.load_model(TRIAGE_MODEL)
ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR, image_size=(224, 224), batch_size=32, shuffle=False
)
file_paths, true_labels = ds.file_paths, np.concatenate([y for x, y in ds], axis=0)
preds = (model.predict(ds) > 0.15).astype(int).flatten()

for i in range(len(true_labels)):
    if true_labels[i] == 0 and preds[i] == 1:
        shutil.copy(
            file_paths[i],
            os.path.join(SPEC_DIR, "negative", os.path.basename(file_paths[i])),
        )
