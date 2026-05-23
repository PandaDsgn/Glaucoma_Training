# Code used to generate: glaucoma_v6_weighted.keras
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import ResNet50

DATA_DIR_TRAIN = "Model_Ready_Dataset/train"
DATA_DIR_TEST = "Model_Ready_Dataset/test"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

# 1. Load Data
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR_TRAIN,
    shuffle=True,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR_TEST,
    shuffle=False,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
)

# 2. Dynamic Class Weight Calculation
train_labels = np.concatenate([y.numpy() for x, y in train_ds], axis=0)
pos = np.sum(train_labels)
total = len(train_labels)
neg = total - pos
weight_for_0 = (1 / neg) * (total / 2.0)
weight_for_1 = (1 / pos) * (total / 2.0)
class_weight = {0: weight_for_0, 1: weight_for_1}

# 3. Augmentation
data_augmentation = tf.keras.Sequential(
    [
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.2),
        layers.RandomZoom(0.15),
    ]
)

# 4. Building with Regularization
base_model = ResNet50(input_shape=(224, 224, 3), include_top=False, weights="imagenet")
base_model.trainable = False
inputs = layers.Input(shape=(224, 224, 3))
x = base_model(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.5)(x)
outputs = layers.Dense(
    1, activation="sigmoid", kernel_regularizer=tf.keras.regularizers.l2(0.01)
)(x)
model = models.Model(inputs, outputs)

# 5. Training
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="binary_crossentropy",
    metrics=["accuracy"],
)
model.fit(train_ds, validation_data=val_ds, epochs=10, class_weight=class_weight)

# 6. Fine-tuning
for layer in model.layers:
    if layer.name == "resnet50":
        layer.trainable = True
        for sub_layer in layer.layers[:-15]:
            sub_layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss="binary_crossentropy",
    metrics=["accuracy"],
)
checkpoint = tf.keras.callbacks.ModelCheckpoint(
    "glaucoma_v6_weighted.keras",
    monitor="val_accuracy",
    save_best_only=True,
    mode="max",
)
model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=20,
    callbacks=[checkpoint],
    class_weight=class_weight,
)
