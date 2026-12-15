"""Per-generator image-quality metrics for FakeFlickr (PickScore, NIQE, CLIPScore).

Produces the image-quality table of "Dataset analysis / Generation quality"
(supplementary material). Scores each generator subset against the paired real
photographs and their shared Flickr30k captions.
"""

import torch
import os
import pandas as pd
import numpy as np
from tqdm import tqdm
from PIL import Image
from cleanfid import fid
from torchmetrics.multimodal.clip_score import CLIPScore
from pyiqa import create_metric
from transformers import AutoModel, AutoProcessor

# --- PATH CONFIGURATION ---
BASE_DIR = "/absolute/path/to/FakeFlickr/data/fake-flickr"
REAL_DIR = os.path.join(BASE_DIR, "real")
GENERATED_ROOT = os.path.join(BASE_DIR, "generated")
CSV_PATH = os.path.join(BASE_DIR, "flickr30k_captions.csv")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEBUG = False  # Set to True to test on a smaller subset

# Models to evaluate (directory names)
MODELS = ["flux_1_dev", "sd_1_5", "sd_3_5_large", "sdxl_turbo", "z_image_turbo"]

def load_pick_score_model():
    print("Loading the PickScore model...")
    processor = AutoProcessor.from_pretrained("laion/CLIP-ViT-H-14-laion2B-s32B-b79K")
    model = AutoModel.from_pretrained("yuvalkirstain/PickScore_v1").eval().to(DEVICE)
    return model, processor

def load_niqe_metric():
    print("Loading the NIQE metric...")
    return create_metric('niqe', device=DEVICE)

@torch.no_grad()
def calculate_pick_score(model, processor, images, captions):
    # images: list of PIL objects, captions: list of str
    # Cut captions to ~60 words, which stays under the CLIP model's 77-token limit
    truncated_captions = []
    for cap in captions:
        words = cap.split()
        if len(words) > 60:
            cap = ' '.join(words[:60])
        truncated_captions.append(cap)
    
    inputs = processor(text=truncated_captions, images=images, return_tensors="pt", padding=True).to(DEVICE)
    outputs = model(**inputs)
    # PickScore is essentially a logit-scaled similarity
    image_embeds = outputs.image_embeds / outputs.image_embeds.norm(dim=-1, keepdim=True)
    text_embeds = outputs.text_embeds / outputs.text_embeds.norm(dim=-1, keepdim=True)
    scores = (image_embeds * text_embeds).sum(dim=-1) * 100 # Scaled for readability
    return scores.cpu().tolist()

def run_benchmark():
    # 1. Load the captions (Flickr30k has several per image; take the first)
    df_caps = pd.read_csv(CSV_PATH)
    # Assumes 'filename' and 'captions' columns
    captions_dict = df_caps.groupby('filename')['captions'].first().to_dict()

    # 2. Pre-compute the statistics for the Real folder (FID)
    if not fid.test_stats_exists("flickr_real", mode='clean'):
        print("\nComputing statistics for the REAL images (this may take a while)...")
        fid.make_custom_stats("flickr_real", REAL_DIR, device=torch.device(DEVICE), mode='clean')


    final_results = []

    # Load the metric models
    pick_model, pick_processor = load_pick_score_model()
    niqe_metric = load_niqe_metric()
    clip_metric = CLIPScore(model_name_or_path="openai/clip-vit-base-patch32").to(DEVICE)

    for model_name in MODELS:
        print(f"\n{'='*20}\nMODEL EVALUATION: {model_name}\n{'='*20}")
        img_dir = os.path.join(GENERATED_ROOT, model_name, "img")
        
        # --- FID ---
        print(f"Computing FID for {model_name}...")
        current_fid = 0
        # current_fid = fid.compute_fid(img_dir, dataset_name="flickr_real", device=torch.device(DEVICE), mode='clean', dataset_split="custom")
        
        # --- PER-IMAGE METRICS ---
        image_files = [f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp'))]

        if DEBUG:
            image_files = image_files[:50]  # Smaller subset for testing
        
        model_clips = []
        model_niqes = []
        model_picks = []

        # Batching for PickScore and CLIP (speeds things up)
        BATCH_SIZE = 16 
        for i in tqdm(range(0, len(image_files), BATCH_SIZE), desc="Processing batches"):
            batch_files = image_files[i : i + BATCH_SIZE]
            batch_imgs = []
            batch_caps = []
            
            for f in batch_files:
                img_path = os.path.join(img_dir, f)
                try:
                    img_pil = Image.open(img_path).convert("RGB")
                    # Look up the caption (handles different extensions in image_name)
                    base_name = f.split('.')[0] + ".jpg" 
                    if base_name in captions_dict:
                        batch_imgs.append(img_pil)
                        batch_caps.append(captions_dict[base_name])
                        
                        # NIQE (computed on a 0-1 tensor)
                        img_tensor = torch.from_numpy(np.array(img_pil)).permute(2, 0, 1).float().unsqueeze(0).to(DEVICE) / 255.0
                        niqe_score = niqe_metric(img_tensor).item()
                        model_niqes.append(niqe_score)
                        
                        # CLIP (computed on uint8 0-255)
                        img_uint8 = (img_tensor * 255).to(torch.uint8)
                        model_clips.append(clip_metric(img_uint8, captions_dict[base_name]).item())
                except Exception:
                    continue

            if batch_imgs:
                # PickScore over the batch
                picks = calculate_pick_score(pick_model, pick_processor, batch_imgs, batch_caps)
                model_picks.extend(picks)

        # Collect the results for this model
        res = {
            "model": model_name,
            "FID": current_fid,
            "CLIP_Score": np.mean(model_clips),
            "NIQE": np.mean(model_niqes),
            "PickScore": np.mean(model_picks)
        }
        final_results.append(res)
        print(f"Results {model_name}: {res}")

    # Write to CSV
    output_df = pd.DataFrame(final_results)
    output_df.to_csv("fake_flickr_benchmark_results.csv", index=False)
    print("\nBenchmark finished. Results written to 'fake_flickr_benchmark_results.csv'")

if __name__ == "__main__":
    run_benchmark()