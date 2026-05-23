# 06_train_specialist.py
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import ResNet50

DATA_DIR = "Specialist_Dataset"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
)

data_augmentation = tf.keras.Sequential(
    [
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomBrightness(factor=0.10),
        layers.RandomContrast(factor=0.10),
    ]
)

AUTOTUNE = tf.data.AUTOTUNE
train_ds = (
    train_ds.cache()
    .map(
        lambda x, y: (data_augmentation(x, training=True), y),
        num_parallel_calls=AUTOTUNE,
    )
    .prefetch(buffer_size=AUTOTUNE)
)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

base_model = ResNet50(input_shape=(224, 224, 3), include_top=False, weights="imagenet")
base_model.trainable = False
inputs = layers.Input(shape=(224, 224, 3))
x = base_model(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.5)(x)
outputs = layers.Dense(1, activation="sigmoid")(x)

model = models.Model(inputs, outputs)
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
model.fit(train_ds, validation_data=val_ds, epochs=10)

for layer in model.layers:
    if layer.name == "resnet50":
        layer.trainable = True
        for sub_layer in layer.layers[:-50]:
            sub_layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),
    loss="binary_crossentropy",
    metrics=["accuracy"],
)
checkpoint = tf.keras.callbacks.ModelCheckpoint(
    "specialist_model.keras", monitor="val_accuracy", save_best_only=True
)
model.fit(train_ds, validation_data=val_ds, epochs=20, callbacks=[checkpoint])
