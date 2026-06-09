import os
import cv2
import numpy as np

# Create folders
os.makedirs("cnn_data/cancerous", exist_ok=True)
os.makedirs("cnn_data/non_cancerous", exist_ok=True)

image_folder = "processed/images"
mask_folder = "processed/masks"

files = os.listdir(image_folder)

count_cancer = 0
count_normal = 0

for file in files:
    img = cv2.imread(os.path.join(image_folder, file), 0)
    mask = cv2.imread(os.path.join(mask_folder, file), 0)

    if img is None or mask is None:
        continue

    if np.sum(mask) > 0:
        cv2.imwrite(f"cnn_data/cancerous/{count_cancer}.png", img)
        count_cancer += 1
    else:
        cv2.imwrite(f"cnn_data/non_cancerous/{count_normal}.png", img)
        count_normal += 1

print("Cancerous images:", count_cancer)
print("Non-Cancerous images:", count_normal)