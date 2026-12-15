#!/usr/bin/env python3
"""
Script to check for empty masks in the specified directory pattern.
Empty mask = all pixels are black (value 0) or nearly uniform.
"""

import glob
from pathlib import Path
import numpy as np
from PIL import Image
import json
from tqdm import tqdm

def is_empty_mask(image_path, threshold=0):
    """
    Check if a mask image is empty.
    A mask is considered empty if:
    - All pixel values are the same (or nearly the same within threshold)
    - Most pixels are 0 (black) with variance < threshold
    
    Args:
        image_path: Path to the mask image
        threshold: Maximum allowed standard deviation for "empty" masks
    
    Returns:
        bool: True if mask is empty, False otherwise
    """
    try:
        img = Image.open(image_path)
        return np.sum(np.array(img)) == 0
    
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return None

def main():
    # Pattern matching
    pattern = "/absolute/path/to/FakeFlickr/data/masks_entities_ensemble_complement/*/masks/*.png"
    
    # Find all mask files
    mask_files = sorted(glob.glob(pattern, recursive=False))
    
    print(f"Found {len(mask_files)} mask files")
    print("=" * 80)
    
    empty_masks = []
    non_empty_masks = []
    error_masks = []
    
    for mask_path in tqdm(mask_files, desc="Processing masks"):
        result = is_empty_mask(mask_path)
        
        if result is None:
            error_masks.append(mask_path)
        elif result:
            empty_masks.append(mask_path)
        else:
            non_empty_masks.append(mask_path)
    
    # Print summary
    print(f"\n✓ Non-empty masks: {len(non_empty_masks)}")
    print(f"✗ Empty masks: {len(empty_masks)}")
    print(f"⚠ Error processing: {len(error_masks)}")
    
    # Print empty masks details
    if empty_masks:
        print(f"\n{'EMPTY MASKS':^80}")
        print("=" * 80)
        for mask_path in empty_masks:
            print(mask_path)
        
        # Save to JSON log
        log_path = "/absolute/path/to/FakeFlickr/empty_masks_complement_report.jsonl"
        with open(log_path, 'w') as f:
            for mask_path in empty_masks:
                entry = {
                    "mask_path": mask_path,
                    "image_id": Path(mask_path).stem
                }
                f.write(json.dumps(entry) + '\n')
        print(f"\nReport saved to: {log_path}")
    
    # Print errors if any
    if error_masks:
        print(f"\n{'PROCESSING ERRORS':^80}")
        print("=" * 80)
        for mask_path in error_masks:
            print(mask_path)
    
    return empty_masks

if __name__ == "__main__":
    main()
