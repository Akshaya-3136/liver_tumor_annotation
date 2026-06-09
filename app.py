import os
import cv2
import numpy as np
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model

app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

model = load_model("tumor_unet.h5", compile=False)
IMAGE_SIZE = 128


def classify_severity(tumor_percentage):
    if tumor_percentage < 3:
        return "Mild"
    elif tumor_percentage < 10:
        return "Moderate"
    else:
        return "Severe"


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    # -------- Upload File --------
    file = request.files["file"]
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(filepath)

    img = cv2.imread(filepath)
    original = img.copy()

    # -------- Preprocess --------
    img_resized = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
    img_resized = img_resized / 255.0
    img_resized = np.expand_dims(img_resized, axis=0)

    prediction = model.predict(img_resized)[0]
    mask = (prediction > 0.5).astype(np.uint8)

    mask_resized = cv2.resize(
        mask,
        (original.shape[1], original.shape[0]),
        interpolation=cv2.INTER_NEAREST
    )

    # -------- Tumor Statistics --------
    tumor_pixels = np.sum(mask_resized)
    total_pixels = mask_resized.shape[0] * mask_resized.shape[1]
    tumor_percentage = (tumor_pixels / total_pixels) * 100 if total_pixels > 0 else 0

    severity = "No Tumor Detected" if tumor_pixels == 0 else classify_severity(tumor_percentage)

    pixel_spacing_mm = 0.5
    tumor_area_mm2 = tumor_pixels * (pixel_spacing_mm ** 2)

    # -------- Highlight Tumor (Red) --------
    overlay = original.copy()
    red_mask = np.zeros_like(original)
    red_mask[:] = [0, 0, 255]
    alpha = 0.4

    overlay = np.where(
        mask_resized[:, :, np.newaxis] == 1,
        cv2.addWeighted(original, 1 - alpha, red_mask, alpha, 0),
        original
    )

    # -------- Draw Green Bounding Box --------
    if tumor_pixels > 0:
        contours, _ = cv2.findContours(
            mask_resized,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(
                overlay,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

    # -------- Save Result --------
    output_path = os.path.join(app.config["UPLOAD_FOLDER"], "result.png")
    cv2.imwrite(output_path, overlay)

    return render_template(
        "index.html",
        uploaded_image=filepath,
        result_image=output_path,
        tumor_area=round(tumor_area_mm2, 2),
        tumor_percentage=round(tumor_percentage, 2),
        severity=severity
    )


if __name__ == "__main__":
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    app.run(debug=True)