#!/usr/bin/env python3
"""
Show a comparison: generated image, original, and both with the mask overlaid.
"""

import os
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image
import numpy as np
from typing import Optional

# Paths
SOURCE="flux_1_dev"
OUTPUT_DIR = f"/absolute/path/to/FakeFlickr/data/fake-flickr-inpaintings/flux_fill_{SOURCE}/img"
ORIGINAL_DIR = f"/absolute/path/to/FakeFlickr/data/for_segmentation/{SOURCE}"
MASKS_DIR = f"/absolute/path/to/FakeFlickr/data/masks_entities_ensemble/{SOURCE}_dilated/masks"

def find_original_image(filename: str) -> Optional[Path]:
    """Locate the original image."""
    stem = Path(filename).stem
    # Try the different extensions
    for ext in ['.jpg', '.jpeg', '.png', '.webp']:
        path = Path(ORIGINAL_DIR) / f"{stem}{ext}"
        if path.exists():
            return path
    return None

def find_mask(filename: str) -> Optional[Path]:
    """Locate the mask for an image."""
    stem = Path(filename).stem
    mask_path = Path(MASKS_DIR) / f"mask_{stem}.png"
    if mask_path.exists():
        return mask_path
    return None

def overlay_mask_on_image(image: Image.Image, mask: Image.Image, alpha: float = 0.5, color: str = 'red') -> Image.Image:
    """
    Overlay the mask on the image with transparency.
    
    Args:
        image: PIL image
        mask: PIL mask (grayscale)
        alpha: mask transparency (0-1)
        color: Mask colour ('red', 'green', 'blue', etc.)
    
    Returns:
        PIL image with the mask overlaid
    """
    # Convert the images to numpy arrays
    img_array = np.array(image).astype(np.float32)
    mask_array = np.array(mask).astype(np.float32) / 255.0  # Normalize to [0, 1]
    
    # RGB colour definitions
    colors = {
        'red': np.array([255, 0, 0]),
        'green': np.array([0, 255, 0]),
        'blue': np.array([0, 0, 255]),
        'yellow': np.array([255, 255, 0]),
        'cyan': np.array([0, 255, 255]),
        'magenta': np.array([255, 0, 255]),
    }
    
    color_rgb = colors.get(color.lower(), colors['red'])
    
    # Blend the mask colour into the image
    # Where mask = 1 show the colour, where mask = 0 show the image
    overlay = img_array.copy()
    for i in range(3):
        overlay[:, :, i] = img_array[:, :, i] * (1 - alpha * mask_array) + color_rgb[i] * alpha * mask_array
    
    return Image.fromarray(np.uint8(overlay))

def display_comparison(generated_img: Image.Image, original_img: Image.Image, 
                      mask: Image.Image, filename: str) -> None:
    """
    Show 4 images in a grid: generated, original, generated+mask, original+mask
    """
    # Resize every image to the same size for consistency
    size = (512, 512)
    generated_resized = generated_img.resize(size, Image.Resampling.LANCZOS)
    original_resized = original_img.resize(size, Image.Resampling.LANCZOS)
    mask_resized = mask.resize(size, Image.Resampling.NEAREST)
    
    # Overlay the mask
    generated_with_mask = overlay_mask_on_image(generated_resized, mask_resized, alpha=0.4, color='red')
    original_with_mask = overlay_mask_on_image(original_resized, mask_resized, alpha=0.4, color='red')
    
    # Create the figure
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    fig.suptitle(f'Comparison: {filename}', fontsize=16, fontweight='bold')
    
    # Row 1: images without the mask
    axes[0, 0].imshow(generated_resized)
    axes[0, 0].set_title('Generated image', fontsize=12)
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(original_resized)
    axes[0, 1].set_title('Original image', fontsize=12)
    axes[0, 1].axis('off')
    
    # Row 2: images with the mask
    axes[1, 0].imshow(generated_with_mask)
    axes[1, 0].set_title('Generated + mask', fontsize=12)
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(original_with_mask)
    axes[1, 1].set_title('Original + mask', fontsize=12)
    axes[1, 1].axis('off')
    
    # Add the mask legend
    red_patch = mpatches.Patch(color='red', label='Mask (red)')
    fig.legend(handles=[red_patch], loc='lower center', ncol=1)
    
    plt.tight_layout()
    plt.show()

def main():
    """Entry point."""
    output_dir = Path(OUTPUT_DIR)
    
    if not output_dir.exists():
        print(f"❌ Directory does not exist: {OUTPUT_DIR}")
        return
    
    # Collect the list of images
    image_files = sorted([f for f in os.listdir(output_dir) 
                         if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))])
    
    if not image_files:
        print(f"❌ No images in {OUTPUT_DIR}")
        return
    
    print(f"✓ Found {len(image_files)} images")
    print(f"Navigate: Q=quit, N=next, P=previous\n")
    
    current_idx = 0
    
    while current_idx < len(image_files):
        filename = image_files[current_idx]
        print(f"[{current_idx + 1}/{len(image_files)}] Showing: {filename}")
        
        # Load the images
        generated_path = output_dir / filename
        original_path = find_original_image(filename)
        mask_path = find_mask(filename)
        
        if not original_path:
            print(f"  ⚠️ No original for {filename}")
            current_idx += 1
            continue
        
        if not mask_path:
            print(f"  ⚠️ No mask for {filename}")
            current_idx += 1
            continue
        
        try:
            generated_img = Image.open(generated_path).convert('RGB')
            original_img = Image.open(original_path).convert('RGB')
            mask_img = Image.open(mask_path).convert('L')
            
            display_comparison(generated_img, original_img, mask_img, filename)
            current_idx += 1
            
        except Exception as e:
            print(f"  ❌ Error loading images: {e}")
            current_idx += 1

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n👋 Stopped by the user.")
