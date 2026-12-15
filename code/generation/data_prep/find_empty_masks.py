#!/usr/bin/env python3
"""
Script for finding empty masks in subfolders.
Empty masks are PNG images whose pixels are all 0 (completely black).
"""

from pathlib import Path
import numpy as np
from PIL import Image
from collections import defaultdict

def is_empty_mask(image_path):
    """
    Check whether a mask is empty (all pixels = 0).
    
    Args:
        image_path: path to the image file
        
    Returns:
        True if the mask is empty, False otherwise
    """
    try:
        img = Image.open(image_path)
        img_array = np.array(img)
        
        # The mask is empty if every pixel equals 0
        is_empty = np.all(img_array == 0)
        return is_empty
    except Exception as e:
        print(f"Error reading {image_path}: {e}")
        return None

def find_empty_masks(root_dir):
    """
    Find all empty masks in subfolders.
    
    Args:
        root_dir: top-level directory to scan
        
    Returns:
        dictionary of results per subdirectory
    """
    results = defaultdict(list)
    root_path = Path(root_dir)
    
    # Walk every subdirectory
    for subdir in root_path.iterdir():
        if not subdir.is_dir():
            continue
        
        print(f"\nScanning: {subdir.name}")
        empty_masks = []
        total_masks = 0
        
        # Look for PNG files in every subdirectory
        masks_dir = subdir / "masks"
        if masks_dir.exists():
            for mask_file in sorted(masks_dir.glob("*.png")):
                total_masks += 1
                if is_empty_mask(mask_file):
                    empty_masks.append(mask_file.name)
                    print(f"  [EMPTY] {mask_file.name}")
        
        results[subdir.name] = {
            'empty': empty_masks,
            'total': total_masks,
            'percentage': (len(empty_masks) / total_masks * 100) if total_masks > 0 else 0
        }
    
    return results

def print_summary(results):
    """Print a summary of the results."""
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    
    total_empty = 0
    total_masks = 0
    
    for subdir, data in results.items():
        empty_count = len(data['empty'])
        total_count = data['total']
        percentage = data['percentage']
        
        total_empty += empty_count
        total_masks += total_count
        
        status = "✓" if empty_count == 0 else "⚠"
        print(f"{status} {subdir:30} | Empty: {empty_count:4} | Total: {total_count:5} | {percentage:5.1f}%")
    
    print("="*80)
    print(f"TOTAL: {total_empty} empty masks out of {total_masks} ({total_empty/total_masks*100:.1f}%)")
    print("="*80)

def save_results(results, output_file):
    """Write the results to a file."""
    with open(output_file, 'w') as f:
        f.write("EMPTY MASK SEARCH RESULTS\n")
        f.write("="*80 + "\n\n")
        
        for subdir, data in results.items():
            f.write(f"{subdir} ({len(data['empty'])}/{data['total']} empty)\n")
            f.write("-"*80 + "\n")
            
            if data['empty']:
                for mask_name in sorted(data['empty']):
                    f.write(f"  - {mask_name}\n")
            else:
                f.write("  No empty masks\n")
            f.write("\n")

if __name__ == "__main__":
    root_directory = "/absolute/path/to/FakeFlickr/data/masks_entities_ensemble"
    
    print(f"Searching for empty masks in: {root_directory}\n")
    
    results = find_empty_masks(root_directory)
    print_summary(results)
    
    # Write the results to a file
    output_file = "/absolute/path/to/FakeFlickr/empty_masks_report.txt"
    save_results(results, output_file)
    print(f"\nWyniki zapisane do: {output_file}")
    
    # Ask whether to delete the empty masks
    print("\n" + "="*80)
    response = input("Delete all empty masks? (Y/n): ").strip().upper()
    
    if response == "Y":
        root_path = Path(root_directory)
        deleted_count = 0
        
        for subdir, data in results.items():
            masks_dir = root_path / subdir / "masks"
            for mask_name in data['empty']:
                mask_file = masks_dir / mask_name
                if mask_file.exists():
                    mask_file.unlink()
                    deleted_count += 1
                    print(f"  ✓ Deleted: {subdir}/masks/{mask_name}")
        
        print("="*80)
        print(f"Deleted {deleted_count} empty masks.")
    else:
        print("Mask deletion cancelled.")
