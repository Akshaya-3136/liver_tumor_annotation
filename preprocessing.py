import os
import numpy as np
import nibabel as nib
import cv2

BASE_DIR = "dataset"
OUTPUT_IMAGE_DIR = "images_png"
OUTPUT_MASK_DIR = "masks_png"

IMG_SIZE = 256  # standard size for model input

os.makedirs(OUTPUT_IMAGE_DIR, exist_ok=True)
os.makedirs(OUTPUT_MASK_DIR, exist_ok=True)

slice_counter = 0

print("Starting correct paired preprocessing...")

for i in range(0, 51):  # Only 0–50

    # Determine volume folder
    if i <= 10:
        vol_folder = "volume_pt1"
    elif i <= 20:
        vol_folder = "volume_pt2"
    elif i <= 30:
        vol_folder = "volume_pt3"
    elif i <= 40:
        vol_folder = "volume_pt4"
    else:
        vol_folder = "volume_pt5"

    volume_path = os.path.join(BASE_DIR, vol_folder, f"volume-{i}.nii")
    mask_path = os.path.join(BASE_DIR, "segmentations", f"segmentation-{i}.nii")

    if not os.path.exists(volume_path) or not os.path.exists(mask_path):
        print(f"Skipping {i} (missing file)")
        continue

    print(f"Processing case {i}")

    vol = nib.load(volume_path).get_fdata()
    mask = nib.load(mask_path).get_fdata()

    # Clip intensities to typical liver range (HU for CT: -100 to 400)
    vol = np.clip(vol, -100, 400)

    # Normalize to 0–255
    vol = ((vol - vol.min()) / (vol.max() - vol.min()) * 255).astype(np.uint8)

    for slice_idx in range(vol.shape[2]):

        img_slice = vol[:, :, slice_idx]
        mask_slice = mask[:, :, slice_idx]

        # Skip empty slices (no liver)
        if mask_slice.sum() == 0:
            continue

        # Resize to IMG_SIZE x IMG_SIZE
        img_slice = cv2.resize(img_slice, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
        mask_slice = cv2.resize(mask_slice, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)

        # Binarize mask
        mask_slice = (mask_slice > 0).astype(np.uint8) * 255

        cv2.imwrite(os.path.join(OUTPUT_IMAGE_DIR, f"img_{slice_counter}.png"), img_slice)
        cv2.imwrite(os.path.join(OUTPUT_MASK_DIR, f"mask_{slice_counter}.png"), mask_slice)

        slice_counter += 1

print("✅ Correct paired preprocessing completed!")