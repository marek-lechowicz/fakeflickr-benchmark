"""Per-image CLIP score (text-image alignment).

One of the metrics reported in "Dataset quality and generation metrics"
(main paper, Table 2).
"""

import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
import pandas as pd
import os
from tqdm import tqdm
import numpy as np

# --- CONFIGURATION ---
# "openai/clip-vit-base-patch32" -> very fast (a few minutes for everything)
# "openai/clip-vit-large-patch14" -> slower, better quality
MODEL_ID = "openai/clip-vit-base-patch32" 
BATCH_SIZE = 64
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")
DEBUG = False

CAPTIONS_CSV = "/absolute/path/to/FakeFlickr/data/fake-flickr/flickr30k_captions.csv"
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
OUTPUT_DIR = "/absolute/path/to/FakeFlickr/image_quality_scores/results_clip_score"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- LOADING ---
print(f"Loading model {MODEL_ID}...")
model = CLIPModel.from_pretrained(MODEL_ID).to(DEVICE)
processor = CLIPProcessor.from_pretrained(MODEL_ID)

print("Loading captions...")
df = pd.read_csv(CAPTIONS_CSV)
captions_map = {}
for _, row in df.iterrows():
    fid = os.path.splitext(str(row['filename']))[0]
    captions_map[fid] = [c.strip() for c in row['captions'].split('|')]

# --- PROCESSING FUNCTION ---
for dataset_name, folder_path in FOLDERS.items():
    if not os.path.exists(folder_path): continue
    print(f"\nProcessing {dataset_name}...")
    
    files = sorted([f for f in os.listdir(folder_path) if f.lower().endswith(('.png', '.jpg', '.webp'))])
    results = []

    if DEBUG:
        files = files[:10]  # Only a few files, for testing
    
    # Batch loop
    for i in tqdm(range(0, len(files), BATCH_SIZE)):
        batch_files = files[i : i + BATCH_SIZE]
        
        # Prepare the data
        images = []
        texts_batch = [] # A list of lists: [[5 captions], [5 captions], ...]
        valid_files = []
        
        for f in batch_files:
            fid = os.path.splitext(f)[0]
            if fid in captions_map:
                try:
                    img = Image.open(os.path.join(folder_path, f)).convert("RGB")
                    images.append(img)
                    texts_batch.append(captions_map[fid][:5]) # Take at most 5 captions
                    valid_files.append(f)
                except:
                    pass
        
        if not images: continue
        
        # 1. Encode the images (one batch)
        # return_tensors="pt" yields pytorch tensors
        inputs_img = processor(images=images, return_tensors="pt", padding=True).to(DEVICE)
        
        with torch.no_grad():
            image_features = model.get_image_features(**inputs_img)
            # Normalise the vectors (required for cosine similarity)
            image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
            
            # 2. Encode the texts
            # Trick: flatten the list of texts, run it through the model, then regroup
            flat_texts = [t for group in texts_batch for t in group]
            # Count how many captions each image has (usually 5)
            counts = [len(g) for g in texts_batch] 
            
            inputs_text = processor(text=flat_texts, return_tensors="pt", padding=True, truncation=True).to(DEVICE)
            text_features = model.get_text_features(**inputs_text)
            text_features = text_features / text_features.norm(p=2, dim=-1, keepdim=True)
            
            # 3. Compute cosine similarity
            # We have N images and M texts (M = N * 5)
            # A plain matmul will not do: each text must be matched to its own image
            
            cursor = 0
            for idx, count in enumerate(counts):
                # Single-image vector [1, D]
                img_vec = image_features[idx].unsqueeze(0) 
                
                # Its caption vectors [5, D]
                txt_vecs = text_features[cursor : cursor + count]
                cursor += count
                
                # Dot product: [1, D] * [D, 5] -> [1, 5]
                # clip score is usually (cosine similarity * 100)
                scores = (img_vec @ txt_vecs.T).squeeze(0) * 100.0
                scores = scores.cpu().numpy().tolist()
                
                res_row = {
                    "filename": valid_files[idx],
                    "mean_score": np.mean(scores),
                    "std_score": np.std(scores)
                }
                for k, s in enumerate(scores):
                    res_row[f"score_{k}"] = s
                results.append(res_row)

    # Save
    df_res = pd.DataFrame(results)
    df_res.to_csv(os.path.join(OUTPUT_DIR, f"{dataset_name}_clip.csv"), index=False)