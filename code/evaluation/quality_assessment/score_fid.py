"""Frechet Inception Distance against the real Flickr30k images.

The FID column of "Dataset quality and generation metrics" (main paper, Table 2).
"""

import torch
from torch.utils.data import DataLoader, Dataset
from torchmetrics.image.fid import FrechetInceptionDistance
from torchvision import transforms
from PIL import Image
import os
from tqdm import tqdm
import pandas as pd


# --- CONFIGURATION ---
REAL_PATH = "/absolute/path/to/FakeFlickr/data/fake-flickr/real"  # Reference (real) directory

# Directories to evaluate
FAKE_FOLDERS = {
    "flux_1_dev": "/absolute/path/to/FakeFlickr/data/fake-flickr/generated/flux_1_dev/img",
    "sd_1_5": "/absolute/path/to/FakeFlickr/data/fake-flickr/generated/sd_1_5/img",
    "sd_3_5_large": "/absolute/path/to/FakeFlickr/data/fake-flickr/generated/sd_3_5_large/img",
    "sdxl_turbo": "/absolute/path/to/FakeFlickr/data/fake-flickr/generated/sdxl_turbo/img",
    "z_image_turbo": "/absolute/path/to/FakeFlickr/data/fake-flickr/generated/z_image_turbo/img",
}

BATCH_SIZE = 64 # FID benefits from large batches; 64-128 fits a 24GB GPU
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_WORKERS = 4

# --- DATASET ---
class FidDataset(Dataset):
    def __init__(self, folder_path):
        self.folder_path = folder_path
        self.files = sorted([f for f in os.listdir(folder_path) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))])
        
        # Standard FID requires 299x299 for InceptionV3
        # Bilinear interpolation (the FID standard)
        self.transform = transforms.Compose([
            transforms.Resize((299, 299)), 
            transforms.ToTensor(), # Converts to float [0, 1]
            # torchmetrics requires uint8 [0, 255] input to match the original FID
            transforms.Lambda(lambda x: (x * 255).byte()) 
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img_path = os.path.join(self.folder_path, self.files[idx])
        try:
            image = Image.open(img_path).convert('RGB')
            return self.transform(image)
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            return None # Handled in collate_fn

def collate_fn(batch):
    return torch.stack([b for b in batch if b is not None])

# --- COMPUTATION ---
def calculate_fid_for_folder(real_loader, fake_loader, name):
    print(f"\n--- Calculating FID for: {name} ---")
    
    # Initialise the metric (feature=2048 is the standard setting)
    fid = FrechetInceptionDistance(feature=2048, normalize=False).to(DEVICE)
    
    # 1. Feed Real Images (Reference)
    # FID first fits the distribution of the real data
    print("Processing Real images...")
    for batch in tqdm(real_loader, desc="Real"):
        batch = batch.to(DEVICE)
        fid.update(batch, real=True)
        
    # 2. Feed Fake Images
    print(f"Processing {name} images...")
    for batch in tqdm(fake_loader, desc="Fake"):
        batch = batch.to(DEVICE)
        fid.update(batch, real=False)
        
    # 3. Compute
    print("Computing Fréchet Distance...")
    result = fid.compute()
    return result.item()

# --- MAIN LOOP ---
if __name__ == "__main__":
    # Build the DataLoader for Real (reused, but torchmetrics' FID
    # needs a reset or a re-feed, so recomputing per loop is safest)
    real_dataset = FidDataset(REAL_PATH)
    real_loader = DataLoader(real_dataset, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, collate_fn=collate_fn)
    
    results = {}

    for name, path in FAKE_FOLDERS.items():
        if not os.path.exists(path):
            print(f"Skipping {name} (path not found)")
            continue
            
        fake_dataset = FidDataset(path)
        fake_loader = DataLoader(fake_dataset, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, collate_fn=collate_fn)
        
        # Compute FID
        score = calculate_fid_for_folder(real_loader, fake_loader, name)
        results[name] = score
        print(f">>> FID for {name}: {score:.4f}")

    # --- FINAL RESULTS ---
    print("\n" + "="*30)
    print(f"{'Model':<15} | {'FID (↓)':<10}")
    print("-" * 30)
    for name, score in sorted(results.items(), key=lambda x: x[1]): # Sort best (lowest) first
        print(f"{name:<15} | {score:<10.4f}")
    print("="*30)

    df = pd.DataFrame(list(results.items()), columns=['Model', 'FID'])
    df.to_csv("/absolute/path/to/FakeFlickr/image_quality_scores/fid_results.csv", index=False)
    print("Saved results to fid_results.csv")