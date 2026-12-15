"""Rescale the real Flickr30k photographs to the inpainting model's resolution.

Produces the "Real Rescaled" subset described in the "Inpainting pipeline"
(main paper): Lanczos interpolation for images, nearest-neighbour for masks. This is
the background-matched control used in Table 6.
"""

import numpy as np
from PIL import Image
import os
from tqdm import tqdm

INPUT_DIR = "/absolute/path/to/FakeFlickr/data/for_segmentation_complement/real"
INPUT_DIR_MASKS = "/absolute/path/to/FakeFlickr/data/masks_entities_ensemble_complement/real/masks"
OUTPUT_DIR = "/absolute/path/to/FakeFlickr/data/for_segmentation_complement/real_rescaled"
OUTPUT_DIR_MASKS = "/absolute/path/to/FakeFlickr/data/masks_entities_ensemble_complement/real_rescaled/masks"


def resize_for_inpainting(image, mask, target_resolution=1024, align=16):
    """
    Rescale the image preserving its aspect ratio so the longer side is 'target_resolution'.
    Round the dimensions to a multiple of 'align' (required by the VAE).
    """
    w, h = image.size
    
    # 1. Compute the scale that maps the longer side to 1024
    scale = target_resolution / max(w, h)
    new_w = int(w * scale)
    new_h = int(h * scale)
    
    # 2. Round to a multiple of 16 (required by Flux/Diffusers)
    # round() keeps us as close as possible to the original aspect ratio
    new_w = round(new_w / align) * align
    new_h = round(new_h / align) * align
    
    # 3. Rescale the IMAGE
    # LANCZOS gives the best image quality
    resized_image = image.resize((new_w, new_h), Image.Resampling.LANCZOS)
    
    # 4. Rescale the MASK (CRITICAL!)
    # Convert the mask if it is a numpy array
    if isinstance(mask, np.ndarray):
        mask = Image.fromarray(mask.astype(np.uint8))
        
    # The mask MUST be resampled with NEAREST.
    # Lanczos here would be a BUG - it creates grey pixels (0-255) along the edges.
    # The inpainting model reads grey pixels as partial transparency and puts artifacts there.
    resized_mask = mask.resize((new_w, new_h), Image.Resampling.NEAREST)
    
    return resized_image, resized_mask, (w, h)


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR_MASKS, exist_ok=True)

    skipped_files = []
    for filename in tqdm(os.listdir(INPUT_DIR), desc="Processing images"):
        if not filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            skipped_files.append(filename)
            continue
        mask_filename = "mask_" + filename.removesuffix('.jpg').removesuffix('.png').removesuffix('.jpeg') + ".png"
        image_path = os.path.join(INPUT_DIR, filename)
        mask_path = os.path.join(INPUT_DIR_MASKS, mask_filename)
        
        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")  # Grayscale mask
        
        resized_image, resized_mask, original_size = resize_for_inpainting(image, mask)
        
        # Save as PNG (lossless) for downstream deep-learning use
        output_filename = filename.removesuffix('.jpg').removesuffix('.jpeg').removesuffix('.png') + '.png'
        output_image_path = os.path.join(OUTPUT_DIR, output_filename)
        output_mask_path = os.path.join(OUTPUT_DIR_MASKS, mask_filename)
        
        resized_image.save(output_image_path)
        resized_mask.save(output_mask_path)
        
        print(f"Processed {filename}: original size {original_size}, resized to {resized_image.size}")

    if skipped_files:
        print("Skipped files (unsupported format):")
        for f in skipped_files:
            print(f"Skipped - {f}")
