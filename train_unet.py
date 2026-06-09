import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

IMG_SIZE = 128   # reduced from 256
TRAIN_IMAGE_PATH = "data/train/images"
TRAIN_MASK_PATH = "data/train/masks"

# -----------------------------
# LOAD DATA
# -----------------------------
def load_data(image_path, mask_path):
    images = []
    masks = []

    image_files = sorted(os.listdir(image_path))
    mask_files = sorted(os.listdir(mask_path))

    print("Total Training Images:", len(image_files))

    for img_file, mask_file in zip(image_files, mask_files):
        img = cv2.imread(os.path.join(image_path, img_file))
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = img / 255.0

        mask = cv2.imread(os.path.join(mask_path, mask_file), 0)
        mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE))
        mask = mask / 255.0
        mask = np.expand_dims(mask, axis=-1)

        images.append(img)
        masks.append(mask)

    return np.array(images), np.array(masks)


X_train, y_train = load_data(TRAIN_IMAGE_PATH, TRAIN_MASK_PATH)

# -----------------------------
# LOSS
# -----------------------------
def dice_loss(y_true, y_pred):
    smooth = 1e-6
    y_true = tf.keras.backend.flatten(y_true)
    y_pred = tf.keras.backend.flatten(y_pred)
    intersection = tf.reduce_sum(y_true * y_pred)
    return 1 - (2. * intersection + smooth) / (
        tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) + smooth
    )

def bce_dice_loss(y_true, y_pred):
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    return bce + dice_loss(y_true, y_pred)

# -----------------------------
# LIGHT U-NET (Reduced Filters)
# -----------------------------
def build_unet(input_shape=(128, 128, 3)):
    inputs = layers.Input(input_shape)

    c1 = layers.Conv2D(32, 3, activation='relu', padding='same')(inputs)
    c1 = layers.Conv2D(32, 3, activation='relu', padding='same')(c1)
    p1 = layers.MaxPooling2D()(c1)

    c2 = layers.Conv2D(64, 3, activation='relu', padding='same')(p1)
    c2 = layers.Conv2D(64, 3, activation='relu', padding='same')(c2)
    p2 = layers.MaxPooling2D()(c2)

    c3 = layers.Conv2D(128, 3, activation='relu', padding='same')(p2)
    c3 = layers.Conv2D(128, 3, activation='relu', padding='same')(c3)

    u4 = layers.UpSampling2D()(c3)
    u4 = layers.concatenate([u4, c2])
    c4 = layers.Conv2D(64, 3, activation='relu', padding='same')(u4)
    c4 = layers.Conv2D(64, 3, activation='relu', padding='same')(c4)

    u5 = layers.UpSampling2D()(c4)
    u5 = layers.concatenate([u5, c1])
    c5 = layers.Conv2D(32, 3, activation='relu', padding='same')(u5)
    c5 = layers.Conv2D(32, 3, activation='relu', padding='same')(c5)

    outputs = layers.Conv2D(1, 1, activation='sigmoid')(c5)

    return models.Model(inputs, outputs)


model = build_unet()

model.compile(
    optimizer='adam',
    loss=bce_dice_loss,
    metrics=['accuracy']
)

model.fit(
    X_train,
    y_train,
    epochs=15,          # reduced from 30
    batch_size=8,       # increased batch size
    validation_split=0.1
)

model.save("unet_model.h5")

print("Fast training completed and model saved!")