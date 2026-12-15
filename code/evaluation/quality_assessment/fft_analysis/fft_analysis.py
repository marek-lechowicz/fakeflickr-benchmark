"""Averaged 2D Fourier magnitude spectra per FakeFlickr subset.

Produces "Dataset analysis / Frequency analysis" (main paper, Fig. 3) and the
extended discussion in the "Frequency analysis" section of the supplementary material:
grayscale, Lanczos-resized to 512x512, 2D FFT, log-magnitude, averaged over
1,000 paired test images.
"""

import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm
from glob import glob

# --- CONFIGURATION ---
IMG_SIZE = 512 
NUM_IMAGES = 1000
CSV_FILENAME = "fourier_selected_ids.csv"
OUTPUT_DIR = "/absolute/path/to/FakeFlickr/quality_assesment/fft_analysis"
DATA_DIR = os.path.join(OUTPUT_DIR, "data")
IMAGES_DIR = os.path.join(OUTPUT_DIR, "images")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(IMAGES_DIR, exist_ok=True)

# Directory map.
# IMPORTANT: the first entry (Real Rescaled) acts as the "anchor".
# Its file list is the one looked up in every other directory.
DATASETS = {
    "real_rescaled": "/absolute/path/to/FakeFlickr/data/fake-flickr/real_rescaled",
    "flux_fill_real_rescaled": "/absolute/path/to/FakeFlickr/data/fake-flickr/generated/flux_fill_real_rescaled/img",
    "flux_fill_flux_1_dev": "/absolute/path/to/FakeFlickr/data/fake-flickr-inpaintings/flux_fill_flux_1_dev/img",
    "flux_fill_sd_3_5_large": "/absolute/path/to/FakeFlickr/data/fake-flickr-inpaintings/flux_fill_sd_3_5_large/img",
    "real": "/absolute/path/to/FakeFlickr/data/fake-flickr/real",
    "flux_1_dev": "/absolute/path/to/FakeFlickr/data/fake-flickr/generated/flux_1_dev/img",
    "sd_1_5": "/absolute/path/to/FakeFlickr/data/fake-flickr/generated/sd_1_5/img",
    "sd_3_5_large": "/absolute/path/to/FakeFlickr/data/fake-flickr/generated/sd_3_5_large/img",
    "sdxl_turbo": "/absolute/path/to/FakeFlickr/data/fake-flickr/generated/sdxl_turbo/img",
    "z_image_turbo": "/absolute/path/to/FakeFlickr/data/fake-flickr/generated/z_image_turbo/img",
}

# Display-name mapping
dict_keys_to_display = {
    "real_rescaled": "Real Rescaled",
    "flux_fill_real_rescaled": "Flux Fill Real Rescaled",
    "flux_fill_flux_1_dev": "Flux Fill Flux 1 Dev",
    "flux_fill_sd_3_5_large": "Flux Fill SD 3.5 Large",
    "real": "Real",
    "flux_1_dev": "Flux 1 Dev",
    "sd_1_5": "SD 1.5",
    "sd_3_5_large": "SD 3.5 Large",
    "sdxl_turbo": "SDXL Turbo",
    "z_image_turbo": "Z Image Turbo",
}

# --- 1. ID SELECTION MECHANISM (ANTI-CONFOUNDER) ---
def load_ids_from_test_file(test_file_path):
    """
    Load the list of image IDs from test.txt.
    Each line holds one image ID (without extension).
    Returns the list of IDs.
    """
    if not os.path.exists(test_file_path):
        raise FileNotFoundError(f"Test file not found: {test_file_path}")
    
    print(f"[INFO] Loading image IDs from {test_file_path}...")
    
    with open(test_file_path, 'r') as f:
        image_ids = [line.strip() for line in f if line.strip()]
    
    print(f"[INFO] Loaded {len(image_ids)} image IDs")
    return image_ids

# --- 2. FFT FUNCTIONS ---
def get_average_spectrum_paired(folder_path, image_ids, size=512):
    """
    Compute average FFT spectrum for paired images.
    
    Args:
        folder_path: Path to folder containing images
        image_ids: List of image IDs (without extension)
        size: Image size for FFT
    
    Returns:
        log-scaled average spectrum
    """
    avg_spectrum = np.zeros((size, size), dtype=np.float64)
    count = 0
    missing = 0
    
    print(f"Processing {folder_path}...")
    
    for image_id in tqdm(image_ids):
        # Handle different extensions - look for a file with a matching ID
        candidates = glob(os.path.join(folder_path, f"{image_id}.*"))
        
        if not candidates:
            missing += 1
            continue
        
        fpath = candidates[0]  # Take the first match

        try:
            img = cv2.imread(fpath, 0) # Grayscale
            if img is None: 
                missing += 1
                continue
            
            img = cv2.resize(img, (size, size), interpolation=cv2.INTER_LANCZOS4)
            
            f = np.fft.fft2(img)
            fshift = np.fft.fftshift(f)
            magnitude = np.abs(fshift)
            
            avg_spectrum += magnitude
            count += 1
        except Exception as e:
            print(f"Error processing {fpath}: {e}")
            missing += 1
            
    if count == 0:
        print(f"[WARNING] No valid images found in {folder_path}!")
        return None

    print(f"  -> Processed: {count}, Missing: {missing}")
    
    avg_spectrum /= count
    # Log scale: log(1 + x)
    avg_log_spectrum = np.log(avg_spectrum + 1.0)
    return avg_log_spectrum

def get_radial_profile(spectrum_2d):
    y, x = np.indices(spectrum_2d.shape)
    center = np.array(spectrum_2d.shape) / 2
    r = np.sqrt((x - center[1])**2 + (y - center[0])**2)
    r = r.astype(int)

    tbin = np.bincount(r.ravel(), spectrum_2d.ravel())
    nr = np.bincount(r.ravel())
    
    # Avoid division by zero
    radialprofile = tbin / np.maximum(nr, 1)
    return radialprofile

def save_spectra_data(spectra_2d, profiles_1d, data_dir):
    """
    Save the spectrum data:
    - 2D spectra as .npy files
    - 1D profiles as .npy files
    - Profile summary as CSV
    """
    print(f"\n[INFO] Saving spectral data to {data_dir}...")
    
    # Save the 2D spectra
    spectra_file = os.path.join(data_dir, "spectra_2d.npz")
    np.savez(spectra_file, **spectra_2d)
    print(f"  -> Saved 2D spectra: {spectra_file}")
    
    # Save the 1D profiles as .npy
    for name, profile in profiles_1d.items():
        profile_path = os.path.join(data_dir, f"profile_1d_{name}.npy")
        np.save(profile_path, profile)
    print(f"  -> Saved {len(profiles_1d)} 1D profiles as .npy files")
    
    # Save the 1D profiles as CSV (for easy downstream analysis)
    csv_path = os.path.join(data_dir, "profiles_1d.csv")
    max_length = max(len(p) for p in profiles_1d.values())
    csv_data = {}
    
    for name, profile in profiles_1d.items():
        padded = np.pad(profile, (0, max_length - len(profile)), mode='constant', constant_values=np.nan)
        csv_data[name] = padded
    
    df = pd.DataFrame(csv_data)
    df.to_csv(csv_path, index=False)
    print(f"  -> Saved profiles as CSV: {csv_path}")
    
    # Save metadata
    metadata = {
        'num_datasets': len(spectra_2d),
        'datasets': list(spectra_2d.keys()),
        'img_size': IMG_SIZE,
        'num_images': len(profiles_1d[list(profiles_1d.keys())[0]] if profiles_1d else [])
    }
    
    metadata_path = os.path.join(data_dir, "metadata.txt")
    with open(metadata_path, 'w') as f:
        f.write("FFT Analysis Metadata\n")
        f.write("=" * 50 + "\n")
        for key, value in metadata.items():
            f.write(f"{key}: {value}\n")
    
    print(f"  -> Saved metadata: {metadata_path}")

# --- 3. MAIN LOGIC ---

# A. Load the ID list from test.txt
test_file_path = "/absolute/path/to/FakeFlickr/data/flickr30k_entities/test.txt"
image_ids = load_ids_from_test_file(test_file_path)

spectra_2d = {}
profiles_1d = {}

# B. Process every directory using the same ID list
for name, path in DATASETS.items():
    if not os.path.exists(path):
        print(f"Skipping {name} - path not found")
        continue
        
    spectrum = get_average_spectrum_paired(path, image_ids, size=IMG_SIZE)
    
    if spectrum is not None:
        spectra_2d[name] = spectrum
        profiles_1d[name] = get_radial_profile(spectrum)[:IMG_SIZE//2]

# --- 4. PLOTTING ---

# --- 5. SAVE DATA AND PLOT ---

# Save the spectrum data
if profiles_1d:
    save_spectra_data(spectra_2d, profiles_1d, DATA_DIR)

# 2D heatmap plot
num_datasets = len(spectra_2d)
if num_datasets > 0:
    import math
    num_cols = math.ceil(num_datasets / 2)
    fig, axes = plt.subplots(2, num_cols, figsize=(4 * num_cols, 9))
    
    # Flatten axes to make indexing easier
    if num_datasets == 1:
        axes = [[axes, None], [None, None]]
    elif num_cols == 1:
        axes = [[axes[0]], [axes[1] if len(axes) > 1 else None]]
    else:
        axes_flat = axes.flatten().tolist()
        axes = [axes_flat[:num_cols], axes_flat[num_cols:]]

    for idx, (name, spec) in enumerate(spectra_2d.items()):
        row = idx // num_cols
        col = idx % num_cols
        ax = axes[row][col]
        
        im = ax.imshow(spec, cmap='inferno')
        ax.set_title(dict_keys_to_display[name], fontsize=10)
        ax.axis('off')
    
    # Hide unused subplots
    for row in axes:
        for ax in row:
            if ax is None:
                continue
    
    plt.tight_layout()
    image_2d_path = os.path.join(IMAGES_DIR, "paired_fourier_2d.png")
    plt.savefig(image_2d_path, dpi=300)
    print(f"\n[INFO] Saved 2D spectrum image: {image_2d_path}")
    plt.show()

    # 1D radial profile plot
    plt.figure(figsize=(10, 6))
    colors = ['black', 'red', 'blue', 'green', 'purple', 'orange']
    
    for i, (name, profile) in enumerate(profiles_1d.items()):
        # Styling: Real thick black, the rest in colour
        lw = 2.5 if "real" in name.lower() else 1.5
        alpha = 1.0 if "real" in name.lower() else 0.8
        ls = '-'
        c = 'black' if "real" in name.lower() else colors[i % len(colors)]
        
        plt.plot(profile, label=dict_keys_to_display[name], linewidth=lw, alpha=alpha, linestyle=ls, color=c)

    plt.title("1D Radial Frequency Profile (Log Magnitude)")
    plt.xlabel("Spatial Frequency (Low -> High)")
    plt.ylabel("Log Energy")
    plt.legend()
    plt.grid(True, alpha=0.3)
    image_1d_path = os.path.join(IMAGES_DIR, "paired_fourier_1d.png")
    plt.savefig(image_1d_path, dpi=300)
    print(f"[INFO] Saved 1D spectrum image: {image_1d_path}")
    plt.show()
    
    print(f"\n[SUCCESS] All results saved to:")
    print(f"  - Images: {IMAGES_DIR}")
    print(f"  - Data: {DATA_DIR}")