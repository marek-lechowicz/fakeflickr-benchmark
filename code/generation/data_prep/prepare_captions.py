#!/usr/bin/env python3
"""
Convert Flickr30k token file to CSV with filename, captions, and resolution.
"""

import csv
import os
import re
from pathlib import Path
from collections import defaultdict
from PIL import Image
import argparse

import yaml


def clean_caption(text):
    """
    Clean up whitespace issues in captions.
    Removes spaces before punctuation marks.
    
    Args:
        text: Caption text to clean
        
    Returns:
        Cleaned caption text
    """
    # Remove spaces before punctuation marks
    text = re.sub(r'\s+([,\.!?;:])', r'\1', text)
    # Fix multiple spaces
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def load_token_file(token_file_path):
    """
    Load the token file and group captions by filename.
    
    Args:
        token_file_path: Path to the .token file
        
    Returns:
        Dictionary mapping filename to list of captions
    """
    captions_dict = defaultdict(list)
    
    with open(token_file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
                
            # Split on tab
            parts = line.split('\t')
            if len(parts) < 2:
                continue
            
            # Extract filename and caption number
            file_caption_id = parts[0]
            caption_text = parts[1]
            
            # Split filename#number format
            if '#' in file_caption_id:
                filename = file_caption_id.split('#')[0]
                cleaned_caption = clean_caption(caption_text)
                captions_dict[filename].append(cleaned_caption)
    
    # Sort captions for each filename (they should already be in order, but just in case)
    for filename in captions_dict:
        captions_dict[filename].sort()
    
    return captions_dict


def get_image_resolution(image_path):
    """
    Get image resolution using PIL.
    
    Args:
        image_path: Path to the image file
        
    Returns:
        Tuple of (width, height) or None if image not found or error
    """
    try:
        if os.path.exists(image_path):
            img = Image.open(image_path)
            return f"{img.width}x{img.height}"
    except Exception as e:
        print(f"Warning: Could not read image {image_path}: {e}")
    
    return None


def convert_to_csv(token_file_path, output_csv_path, captions_separator, image_dir=None):
    """
    Convert token file to CSV format.
    
    Args:
        token_file_path: Path to the .token file
        output_csv_path: Path to output CSV file
        image_dir: Optional path to directory containing images
    """
    print(f"Loading token file: {token_file_path}")
    captions_dict = load_token_file(token_file_path)
    
    print(f"Found {len(captions_dict)} unique images")
    print(f"Writing to CSV: {output_csv_path}")
    
    with open(output_csv_path, 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = ['filename', 'captions', 'resolution']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
        writer.writeheader()
        
        # Sort by filename for consistent output
        for filename in sorted(captions_dict.keys()):
            captions = captions_dict[filename]
            
            # Get resolution if image directory provided
            resolution = None
            if image_dir:
                image_path = os.path.join(image_dir, filename)
                resolution = get_image_resolution(image_path)
            
            # Join all captions with a delimiter (pipe character)
            captions_str = captions_separator.join(captions)
            
            writer.writerow({
                'filename': filename,
                'captions': captions_str,
                'resolution': resolution if resolution else 'Unknown'
            })
    
    print(f"Done! CSV file created with {len(captions_dict)} entries")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Convert Flickr30k token file to CSV format'
    )
    parser.add_argument(
        '-t', '--token_file',
        default="data/flickr30k/results_20130124.token",
        help='Path to the .token file'
    )
    parser.add_argument(
        '-o', '--output',
        default="data/flickr30k/flickr30k_captions.csv",
        help='Output CSV file path (default: same directory as token file with .csv extension)'
    )
    parser.add_argument(
        '-i', '--image-dir',
        default="data/flickr30k-images",
        help='Path to directory containing images (optional, for resolution extraction)'
    )
    parser.add_argument(
        '-c', '--config',
        default="config/generation_config.yaml",
        help='Path to the YAML configuration file'
    )
    
    args = parser.parse_args()
    
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    captions_separator = config.get("captions_separator", " | ")
    
    # Determine output path
    if args.output is None:
        token_path = Path(args.token_file)
        output_path = token_path.parent / f"{token_path.stem}.csv"
    else:
        output_path = args.output
    
    convert_to_csv(args.token_file, output_path, captions_separator, args.image_dir)
