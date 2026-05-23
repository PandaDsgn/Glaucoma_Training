import os

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

IMAGE_DIR = "REFUGE2/train/images/"
MASK_DIR = "REFUGE2/train/mask/"

IMG_SIZE = 256
BATCH_SIZE = 8


def load_data(image_dir, mask_dir):
    image_paths = sorted(
        [
            os.path.join(image_dir, f)
            for f in os.listdir(image_dir)
            if f.endswith(".jpg")
        ]
    )
    mask_paths = sorted(
        [os.path.join(mask_dir, f) for f in os.listdir(mask_dir) if f.endswith(".bmp")]
    )
    return image_paths, mask_paths


def process_path(image_path, mask_path):
    img = tf.io.read_file(image_path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
    img = img / 255.0

    mask = tf.io.read_file(mask_path)
    mask = tf.image.decode_bmp(mask, channels=3)
    mask = tf.image.rgb_to_grayscale(mask)

    mask = tf.image.resize(mask, [IMG_SIZE, IMG_SIZE])
    mask = mask / 255.0

    return img, mask


image_paths, mask_paths = load_data(IMAGE_DIR, MASK_DIR)
dataset = tf.data.Dataset.from_tensor_slices((image_paths, mask_paths))
dataset = dataset.map(process_path).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


def build_unet(input_shape=(256, 256, 3)):
    inputs = layers.Input(shape=input_shape)

    c1 = layers.Conv2D(32, (3, 3), activation="relu", padding="same")(inputs)
    c1 = layers.Conv2D(32, (3, 3), activation="relu", padding="same")(c1)
    p1 = layers.MaxPooling2D((2, 2))(c1)

    c2 = layers.Conv2D(64, (3, 3), activation="relu", padding="same")(p1)
    c2 = layers.Conv2D(64, (3, 3), activation="relu", padding="same")(c2)
    p2 = layers.MaxPooling2D((2, 2))(c2)

    c3 = layers.Conv2D(128, (3, 3), activation="relu", padding="same")(p2)
    c3 = layers.Conv2D(128, (3, 3), activation="relu", padding="same")(c3)

    u4 = layers.UpSampling2D((2, 2))(c3)
    u4 = layers.Concatenate()([u4, c2])
    c4 = layers.Conv2D(64, (3, 3), activation="relu", padding="same")(u4)
    c4 = layers.Conv2D(64, (3, 3), activation="relu", padding="same")(c4)

    u5 = layers.UpSampling2D((2, 2))(c4)
    u5 = layers.Concatenate()([u5, c1])
    c5 = layers.Conv2D(32, (3, 3), activation="relu", padding="same")(u5)
    c5 = layers.Conv2D(32, (3, 3), activation="relu", padding="same")(c5)

    outputs = layers.Conv2D(1, (1, 1), activation="sigmoid")(c5)

    model = models.Model(inputs=[inputs], outputs=[outputs])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


model = build_unet()

checkpoint = tf.keras.callbacks.ModelCheckpoint(
    "optic_disc_unet.keras", monitor="loss", save_best_only=True, verbose=1
)

print("Starting U-Net Training...")
history = model.fit(dataset, epochs=20, callbacks=[checkpoint])

print("U-Net successfully trained and saved as 'optic_disc_unet.keras'!")
