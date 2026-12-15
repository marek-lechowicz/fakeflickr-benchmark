"""Per-image HPSv2 score (human-preference alignment).

One of the metrics reported in "Dataset quality and generation metrics"
(main paper, Table 2).
"""

# Set to True to process only a few images while testing
import hpsv2
import os
import pandas as pd
from tqdm import tqdm
import numpy as np
import torch

# --- CONFIGURATION ---
CAPTIONS_CSV = "/absolute/path/to/FakeFlickr/data/fake-flickr/flickr30k_captions.csv"

# Adjust to your own paths
FOLDERS = {
    "real": "/absolute/path/to/FakeFlickr/data/fake-flickr/real",
    "flux_1_dev": "/absolute/path/to/FakeFlickr/data/fake-flickr/generated/flux_1_dev/img",
    "sd_1_5": "/absolute/path/to/FakeFlickr/data/fake-flickr/generated/sd_1_5/img",
    "sd_3_5_large": "/absolute/path/to/FakeFlickr/data/fake-flickr/generated/sd_3_5_large/img",
    "sdxl_turbo": "/absolute/path/to/FakeFlickr/data/fake-flickr/generated/sdxl_turbo/img",
    "z_image_turbo": "/absolute/path/to/FakeFlickr/data/fake-flickr/generated/z_image_turbo/img",
    "real_rescaled": "/absolute/path/to/FakeFlickr/data/for_segmentation/real_rescaled",
    "flux_fill_real_rescaled": "/absolute/path/to/FakeFlickr/data/fake-flickr-inpaintings/generated/flux_fill_real_rescaled/img",
    "flux_fill_flux_1_dev": "/absolute/path/to/FakeFlickr/data/fake-flickr-inpaintings/flux_fill_flux_1_dev/img",
    "flux_fill_sd_3_5_large": "/absolute/path/to/FakeFlickr/data/fake-flickr-inpaintings/flux_fill_sd_3_5_large/img",
}
OUTPUT_CSV_DIR = "/absolute/path/to/FakeFlickr/data/image_quality_scores/results_hpsv2"
os.makedirs(OUTPUT_CSV_DIR, exist_ok=True)
DEBUG = False

# --- 0. LOAD THE TEST LIST ---
TEST_IDS_FILE = "/absolute/path/to/FakeFlickr/data/flickr30k_entities/test.txt"
print("Loading test IDs...")
with open(TEST_IDS_FILE, "r") as f:
    test_ids = set(line.strip() for line in f if line.strip())
print(f"Loaded {len(test_ids)} test IDs.")

# --- 1. LOAD THE CAPTIONS ---
print("Loading captions map...")
df_captions = pd.read_csv(CAPTIONS_CSV)
captions_map = {}

for idx, row in df_captions.iterrows():
    filename = str(row['filename'])
    file_id = os.path.splitext(filename)[0]
    captions_list = [c.strip() for c in row['captions'].split('|')]
    captions_map[file_id] = captions_list

print(f"Loaded {len(captions_map)} caption entries.")

# --- 2. PROCESSING LOOP ---
for dataset_name, folder_path in FOLDERS.items():
    if not os.path.exists(folder_path):
        print(f"Skipping {dataset_name}: Path not found.")
        continue

    print(f"\nProcessing dataset: {dataset_name}...")
    
    image_files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))]
    # Filter: test-split images only
    image_files = [f for f in image_files if os.path.splitext(f)[0] in test_ids]
    image_files.sort()
    print(f"  Found {len(image_files)} test images (out of test set of {len(test_ids)}).")
    
    results = []
    
    # Iterate over each file separately
    for img_file in tqdm(image_files):
        file_id = os.path.splitext(img_file)[0]
        
        if file_id not in captions_map:
            continue
            
        img_path = os.path.join(folder_path, img_file)
        current_captions = captions_map[file_id] # The list of 5 captions
        
        try:
            # Scores for this particular image
            img_scores = []
            
            # --- LOOP OVER CAPTIONS (the safest approach) ---
            for caption in current_captions:
                # Pass: (image path, a single caption string)
                # This is the library's primary documented usage.
                score = hpsv2.score(img_path, caption)
                
                # HPSv2 always returns a list (even for one item), e.g. [0.234]
                # Extract the float.
                if isinstance(score, list):
                    val = score[0]
                elif isinstance(score, torch.Tensor):
                    val = score.item()
                elif isinstance(score, np.ndarray):
                    val = score.item()
                else:
                    val = float(score)
                
                img_scores.append(val)

            # --- WRITE THE RESULTS ---
            row_data = {
                "filename": img_file,
                "mean_score": np.mean(img_scores),
                "std_score": np.std(img_scores)
            }
            # Add columns score_0, score_1...
            for i, s in enumerate(img_scores):
                row_data[f"score_{i}"] = s
                
            results.append(row_data)

        except Exception as e:
            print(f"Error processing {img_file}: {e}")

    # --- WRITE CSV ---
    if results:
        df_out = pd.DataFrame(results)
        output_path = os.path.join(OUTPUT_CSV_DIR, f"{dataset_name}_hpsv2_detailed.csv")
        df_out.to_csv(output_path, index=False)
        print(f"Saved {len(df_out)} scores to {output_path}")

print("\nProcessing complete!")