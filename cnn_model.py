import tensorflow as tf
from tensorflow.keras import layers

def build_cnn():
    model = tf.keras.Sequential([
        layers.Conv2D(32, 3, activation='relu', input_shape=(128,128,1)),
        layers.MaxPooling2D(),
        
        layers.Conv2D(64, 3, activation='relu'),
        layers.MaxPooling2D(),
        
        layers.Conv2D(128, 3, activation='relu'),
        layers.MaxPooling2D(),
        
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(1, activation='sigmoid')
    ])

    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    return model