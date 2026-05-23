import os

import matplotlib.pyplot as plt

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # 0=all, 1=info, 2=warning, 3=error
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

print("Initializing")

TRIAGE_MODEL_PATH = "triage_model.keras"
SPECIALIST_MODEL_PATH = "specialist_model.keras"
TEST_DATA_DIR = "Model_Ready_Dataset/test"

TRIAGE_THRESHOLD = 0.15
SPECIALIST_THRESHOLD = 0.5

triage_model = tf.keras.models.load_model(TRIAGE_MODEL_PATH)
specialist_model = tf.keras.models.load_model(SPECIALIST_MODEL_PATH)

test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DATA_DIR, image_size=(224, 224), batch_size=32, shuffle=False
)

class_names = test_ds.class_names
true_labels = np.concatenate([y for x, y in test_ds], axis=0)

print("Running Doctor 1")
triage_preds_raw = triage_model.predict(test_ds)
triage_preds_binary = (triage_preds_raw > TRIAGE_THRESHOLD).astype(int).flatten()

final_predictions = []

print("Running Doctor 2")
specialist_preds_raw = specialist_model.predict(test_ds)

for i in range(len(true_labels)):
    if triage_preds_binary[i] == 0:
        final_predictions.append(0)
    else:
        doc2_binary = 1 if specialist_preds_raw[i][0] > SPECIALIST_THRESHOLD else 0
        final_predictions.append(doc2_binary)

final_predictions = np.array(final_predictions)

print("\nReport:")
print(classification_report(true_labels, final_predictions, target_names=class_names))

cm = confusion_matrix(true_labels, final_predictions)

plt.figure(figsize=(8, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Purples",
    xticklabels=class_names,
    yticklabels=class_names,
)
plt.show()

print("Complete")
