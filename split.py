import os
from sklearn.model_selection import train_test_split
import shutil

images = os.listdir("processed/images")

train, test = train_test_split(images, test_size=0.2, random_state=42)
train, val = train_test_split(train, test_size=0.1, random_state=42)

def move(files, folder):
    os.makedirs(f"data/{folder}/images", exist_ok=True)
    os.makedirs(f"data/{folder}/masks", exist_ok=True)
    
    for f in files:
        shutil.copy(f"processed/images/{f}", f"data/{folder}/images/{f}")
        shutil.copy(f"processed/masks/{f}", f"data/{folder}/masks/{f}")

move(train,"train")
move(val,"val")
move(test,"test")

print("Dataset split done.")