"""Per-image MUSIQ score (reference-free perceptual quality).

One of the metrics reported in "Dataset quality and generation metrics"
(main paper, Table 2).
"""

import torch
from torch.utils.data import Dataset, DataLoader
import pyiqa
import os
import pandas as pd
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

# --- CONFIGURATION ---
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

OUTPUT_CSV_DIR = "/absolute/path/to/FakeFlickr/image_quality_scores/results_musiq_ava"          # Where to write the CSV
BATCH_SIZE = 1                            # Smaller batch = safer on VRAM at high resolution
IMAGE_SIZE = (1024, 1024)                 # MUSIQ prefers large images; at 512x512 the score is less precise.
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
NUM_WORKERS = 4
DEBUG = False  # Set to True to process only a few images while testing

# Make sure the results directory exists
os.makedirs(OUTPUT_CSV_DIR, exist_ok=True)

# --- DATASET (also returns the file name) ---
class ImageScoreDataset(Dataset):
    def __init__(self, folder_path, img_size):
        self.folder_path = folder_path
        self.files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))]
        # Sort so the order is reproducible
        self.files.sort()
        
        self.transform = transforms.Compose([
            # transforms.Resize(img_size),
            transforms.ToTensor(), # [0, 1]
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        filename = self.files[idx]
        img_path = os.path.join(self.folder_path, filename)
        
        try:
            image = Image.open(img_path).convert('RGB')
            tensor = self.transform(image)
            return tensor, filename
        except Exception as e:
            print(f"Error loading {filename}: {e}")
            # Return a dummy tensor and an empty name; filtered out later
            return torch.zeros(3, IMAGE_SIZE[0], IMAGE_SIZE[1]), "ERROR"

# --- MODEL INITIALISATION ---
print(f"Loading MUSIQ model on {DEVICE}...")
# "musiq" - the koniq10k-trained variant
metric = pyiqa.create_metric('musiq', device=DEVICE, as_loss=False)

# --- PROCESSING LOOP ---
for dataset_name, folder_path in FOLDERS.items():
    if not os.path.exists(folder_path):
        print(f"Skipping {dataset_name}: Path not found.")
        continue

    print(f"\nProcessing dataset: {dataset_name}...")
    
    dataset = ImageScoreDataset(folder_path, IMAGE_SIZE)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    
    # Lists for the results
    all_filenames = []
    all_scores = []

    if DEBUG:
        i = 0
    with torch.no_grad():
        for images, filenames in tqdm(loader, desc=f"Scoring {dataset_name}"):
            images = images.to(DEVICE)
            
            # Compute the score (returns a [Batch, 1] tensor)
            scores = metric(images)
            
            # Convert to a list of floats
            scores_list = scores.cpu().numpy().flatten().tolist()
            
            all_filenames.extend(filenames)
            all_scores.extend(scores_list)

            if DEBUG:
                i += 1
                if i >= 10:
                    break

    # --- ERROR FILTERING ---
    # Drop entries where the image failed to load
    clean_data = []
    for fname, score in zip(all_filenames, all_scores):
        if fname != "ERROR":
            clean_data.append({"filename": fname, "musiq_score": score})

    # --- WRITE CSV ---
    df = pd.DataFrame(clean_data)
    output_path = os.path.join(OUTPUT_CSV_DIR, f"{dataset_name}_musiq.csv")
    df.to_csv(output_path, index=False)
    
    print(f"Saved {len(df)} scores to {output_path}")

print("\nProcessing complete! All CSVs ready.")