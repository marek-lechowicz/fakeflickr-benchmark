"""Helpers for the generation pipeline: aspect-ratio bucketing, seeding and I/O.

The bucketing logic implements the resolution grids documented in
"Generation hyperparameters" (supplementary material); seeds are derived per image and recorded
in the released generation logs.
"""

import os
from pathlib import Path
from PIL import Image
import pandas as pd

MP1_ASPECT_RATIOS = {
    "1:1":  (1024, 1024),
    "5:4":  (1152, 896),
    "4:3":  (1152, 896),
    "3:2":  (1216, 832),
    "16:9": (1344, 768),
    "21:9": (1536, 640), 
    "4:5":  (896, 1152),
    "3:4":  (896, 1152),
    "2:3":  (832, 1216),
    "9:16": (768, 1344)
}

SD15_ASPECT_RATIOS = {
    "1:1":  (512, 512),
    "5:4":  (576, 448),   # 1.28 ratio (Close to 1.25)
    "4:3":  (576, 448),   # 1.28 ratio (Compromise for 1.33 to stay divisible by 64)
    "3:2":  (640, 448),   # 1.42 ratio (Close to 1.5)
    "16:9": (704, 384),   # 1.83 ratio (Close to 1.77)
    "21:9": (768, 320),   # 2.40 ratio (Close to 2.33)
    "4:5":  (448, 576),
    "3:4":  (448, 576),
    "2:3":  (448, 640),
    "9:16": (384, 704)
}

ASPECT_RATIOS = {
    "1:1": (8, 8),        # square
    "5:4": (10, 8),       # landscape (1.25)
    "4:3": (12, 9),       # landscape (1.33)
    "3:2": (12, 8),       # landscape (1.5)
    "16:9": (16, 9),      # widescreen (1.78)
    "4:5": (8, 10),       # portrait (0.8)
    "3:4": (9, 12),       # portrait (0.75)
    "2:3": (8, 12),       # portrait (0.67)
    "9:16": (9, 16),      # tall (0.56)
}

IMAGE_RESOLUTION_COLUMN = "resolution"

def get_optimal_aspect_ratio_bucket(original_w, original_h, model_base=1024, mp1_buckets=False):
    """
    Finds the closest classical photography aspect ratio bucket for given dimensions.

    Args:
        original_w (int): The width of original image (e.g., 500).
        original_h (int): The height of original image (e.g., 332).
        model_base (int): The native resolution of the model (512 for SD1.5, 1024 for SDXL).
        stride (int): The pixel divisor required by the model (usually 8, 32, or 64). 
                      64 is the safest bet for modern models (SDXL/Flux).

    Returns:
        tuple: (generate_w, generate_h) - The resolution to put into the generator using
               the closest classical photography ratio.
    """
    if model_base % 64 != 0:
        raise ValueError("model_base must be a multiple of 64")

    original_ratio = original_w / original_h
    
    if (mp1_buckets and model_base == 512):
        aspect_ratios = SD15_ASPECT_RATIOS
    elif (mp1_buckets and model_base == 1024):
        aspect_ratios = MP1_ASPECT_RATIOS
    elif not mp1_buckets:
        aspect_ratios = ASPECT_RATIOS
    else:
        raise ValueError(f"Invalid combination of parameters. mp1_buckets {mp1_buckets} model_base {model_base}. Expected mp1_buckets True/False and model_base 512 or 1024.")
    
    closest_ratio_name = min(aspect_ratios, key=lambda r: abs((aspect_ratios[r][0] / aspect_ratios[r][1]) - original_ratio))
    ratio = aspect_ratios[closest_ratio_name]
    ratio_w, ratio_h = ratio
    if mp1_buckets:
        return ratio_w, ratio_h
    
    scale_factor = (model_base // aspect_ratios["1:1"][0])
    ratio_w, ratio_h = ratio_w * scale_factor, ratio_h * scale_factor
    return ratio_w, ratio_h

IMAGE_RESOLUTION_COLUMN = "resolution"

def is_missing_image_resolution_annotations(df):
    """
    Check if the dataframe is missing image resolution annotations.
    """
    return IMAGE_RESOLUTION_COLUMN not in df.columns or df[IMAGE_RESOLUTION_COLUMN].isnull().any()


def add_missing_image_resolution_annotations(images_path: str, annotations: pd.DataFrame) -> pd.DataFrame:
    """
    Image resolution data to avoid loading images each time.
    """
    df = annotations
    if not is_missing_image_resolution_annotations(df):
        return df

    if IMAGE_RESOLUTION_COLUMN not in df.columns:
        df[IMAGE_RESOLUTION_COLUMN] = None
    
    for idx, row in df[df[IMAGE_RESOLUTION_COLUMN].isnull()].iterrows():
        try:
            if "real" in images_path:
                image_path = row["filename"].removesuffix(".jpg") + ".png"
            else:
                image_path = row["filename"].removesuffix(".jpg") + ".webp"
                
            with Image.open(os.path.join(images_path, image_path)) as img:
                width, height = img.size
                df.at[idx, IMAGE_RESOLUTION_COLUMN] = f"{width}x{height}"
        except Exception as e:
            print(f"Error loading image {os.path.join(images_path, image_path)}: {e}") # pyright: ignore[reportPossiblyUnboundVariable]
            df.at[idx, IMAGE_RESOLUTION_COLUMN] = None
    
    df[IMAGE_RESOLUTION_COLUMN] = df[IMAGE_RESOLUTION_COLUMN].astype(str)
    return df


def load_annotations(images_path: str, annotations_path: str, is_inpainting: bool) -> pd.DataFrame:
    """
    Load annotations and add missing image resolution annotations if needed.
    """
    if Path(annotations_path).suffix.lower() == ".csv":
        df = pd.read_csv(annotations_path)
        if is_missing_image_resolution_annotations(df):
            df = add_missing_image_resolution_annotations(images_path, df)
            df.to_csv(annotations_path, index=False)
    elif Path(annotations_path).suffix.lower() == ".jsonl":
        df = pd.read_json(annotations_path, lines=True)
        if "image_file" in df.columns:
            df = df.rename(columns={"image_file": "filename"})
        if is_missing_image_resolution_annotations(df):
            df = add_missing_image_resolution_annotations(images_path, df)
            df.to_json(annotations_path, orient="records", lines=True)
    else:
        raise ValueError("Unsupported annotations file format. Only CSV and JSONL are supported.")    

    return df


def clean_output_directory(output_path: str):
    """
    Clean the output directory by removing all files and subdirectories.
    
    Args:
        output_path: Path to the output directory to be cleaned
    """
    if os.path.exists(output_path):
        for root, dirs, files in os.walk(output_path, topdown=False):
            for name in files:
                os.remove(os.path.join(root, name))
            for name in dirs:
                os.rmdir(os.path.join(root, name))
        print(f"Cleaned output directory: {output_path}")
    else:
        print(f"Output directory has not existed before: {output_path}")

