"""Dilate the entity masks before inpainting.

Part of the "Inpainting pipeline" (main paper): widens the mask slightly so the
repainted entity is not constrained to the exact segmentation boundary.
"""

import cv2
import numpy as np
import os
from PIL import Image

INPUT_DIR = "/absolute/path/to/FakeFlickr/data/masks_entities_ensemble_complement/"


def get_hybrid_adaptive_dilation(mask, image_shape, min_dilation_ratio=0.015, max_dilation_ratio=0.05):
    h, w = image_shape[:2]
    long_edge = max(h, w)
    
    # More robust - use the geometric mean, as in the notebook
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    mean_thickness = 2 * dist[mask > 0].mean()
    median_thickness = 2 * np.median(dist[mask > 0])
    object_thickness = np.sqrt(mean_thickness * median_thickness)
    
    # Alternative: normalise relative to the image size
    thickness_threshold = long_edge * 0.2
    normalized_thickness = min(object_thickness / thickness_threshold, 1.0)
    
    current_ratio = max_dilation_ratio - (normalized_thickness * (max_dilation_ratio - min_dilation_ratio))
    k_size = int(long_edge * current_ratio)
    
    if k_size % 2 == 0: k_size += 1
    return max(3, k_size)

if __name__ == "__main__":
    skipped_files = {}
    for dir in os.listdir(INPUT_DIR):
        if dir == "real" or dir.endswith("_dilated"):
            continue

        for mask_filename in os.listdir(os.path.join(INPUT_DIR, dir, "masks")):
            if not mask_filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                skipped_files[mask_filename] = "unsupported format"
                continue
            output_dir = os.path.join(INPUT_DIR, dir + "_dilated", "masks")
            output_mask_path = os.path.join(output_dir, mask_filename)

            if os.path.exists(output_mask_path):
                # print(f"Already processed {mask_filename}, skipping.")
                continue

            try:
                mask = Image.open(os.path.join(INPUT_DIR, dir, "masks", mask_filename)).convert("L")  # Grayscale mask
                
                k_size = get_hybrid_adaptive_dilation(np.array(mask), mask.size[::-1])
                kernel = np.ones((k_size, k_size), np.uint8)
                output_mask = cv2.dilate(np.array(mask), kernel)
                
                os.makedirs(output_dir, exist_ok=True)
                Image.fromarray(output_mask).save(output_mask_path)
                
                print(f"Processed {output_mask_path}")
            except Exception as e:
                print(f"Error processing {output_mask_path}: {e}")
                skipped_files[mask_filename] = str(e)

    if skipped_files:
        print("Skipped files (unsupported format):")
        for f, reason in skipped_files.items():
            print(f"Skipped - {f}. Reason: {reason}")