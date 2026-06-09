import numpy as np
import cv2
import os
from sklearn.model_selection import train_test_split
from cnn_model import build_cnn

def load_images(folder, label):
    images = []
    labels = []
    
    for file in os.listdir(folder):
        img = cv2.imread(os.path.join(folder, file), 0)
        if img is None:
            continue
        img = img / 255.0
        images.append(img)
        labels.append(label)
    
    return images, labels


cancer_images, cancer_labels = load_images("cnn_data/cancerous", 1)
normal_images, normal_labels = load_images("cnn_data/non_cancerous", 0)

images = np.array(cancer_images + normal_images)
labels = np.array(cancer_labels + normal_labels)

images = images[..., np.newaxis]

x_train, x_test, y_train, y_test = train_test_split(
    images, labels, test_size=0.2, random_state=42
)

model = build_cnn()

history = model.fit(
    x_train, y_train,
    epochs=5,
    batch_size=16,
    validation_split=0.1
)

loss, acc = model.evaluate(x_test, y_test)

model.save("cnn_classifier.h5")

print("\n✅ CNN Training Completed")
print("Test Accuracy:", acc)