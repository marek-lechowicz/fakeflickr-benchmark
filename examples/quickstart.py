"""FakeFlickr quickstart: download the test split of two paired tasks and evaluate a detector on them.

  1. Full-image detection:       <generator> vs. real photographs              (1,000 + 1,000 images)
  2. Edit-vs-base detection:     <editor> edits vs. their exact unedited bases (1,000 + 1,000 images)

The dataset is gated: accept its terms on https://huggingface.co/datasets/marek-lechowicz/FakeFlickr
and log in once with `hf auth login` (or set HF_TOKEN).

    pip install huggingface_hub pillow numpy pandas scikit-learn
    python quickstart.py --generator sdxl_turbo --editor flux_fill --base sd_3_5_large

`score_image` below is a deliberately simple stand-in (spectral smoothness of the image); replace it with
your detector. Higher scores must mean "more likely fake / edited". On the test split this toy score
separates SDXL Turbo images from real photographs well (AUC about 0.94: generated images are smoother and
stored in a different format), but it is close to chance on edit-vs-base pairs, where the two classes
share their background. That gap is what the edit-vs-base task is designed to expose.
"""
import argparse
import io
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

REPO = "marek-lechowicz/FakeFlickr"
GENERATORS = ["flux_1_dev", "sd_1_5", "sd_3_5_large", "sdxl_turbo", "z_image_turbo"]
BASES = ["real_rescaled", "flux_1_dev", "sd_3_5_large"]


def download(subsets, data_dir, split="test"):
    patterns = [f"data/{s}/{split}-*.tar" for s in subsets]
    return Path(snapshot_download(REPO, repo_type="dataset", allow_patterns=patterns, local_dir=data_dir))


def read_split(root, subset, split="test"):
    """Yield (image_id, PIL image) from all shards of one subset and split."""
    for shard in sorted((root / "data" / subset).glob(f"{split}-*.tar")):
        with tarfile.open(shard) as tf:
            for m in tf:
                if m.isfile():
                    image_id = m.name.rsplit(".", 1)[0]
                    yield image_id, Image.open(io.BytesIO(tf.extractfile(m).read())).convert("RGB")


def score_image(img: Image.Image) -> float:
    """Toy detector: share of spectral energy in the central low-frequency band (center 256 crop).
    Smoother images score higher; generated images tend to be smoother than camera photographs."""
    g = np.asarray(img.convert("L"), dtype=np.float32)
    h, w = g.shape
    s = min(256, h, w)
    g = g[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
    f = np.abs(np.fft.fftshift(np.fft.fft2(g - g.mean())))
    c, r = s // 2, s // 8
    low = f[c - r:c + r, c - r:c + r].sum()
    return float(low / (f.sum() + 1e-8))


def evaluate(name, neg, pos):
    """neg/pos: dict image_id -> score. Pairs are matched by Flickr30k id."""
    ids = sorted(set(neg) & set(pos))
    y = np.r_[np.zeros(len(ids)), np.ones(len(ids))]
    s = np.r_[[neg[i] for i in ids], [pos[i] for i in ids]]
    # accuracy needs a threshold; here it is the median score, i.e. calibrated on the test set itself
    acc = ((s > np.median(s)) == y).mean()
    print(f"{name:45s} pairs={len(ids)}  AUC={roc_auc_score(y, s):.3f}  AP={average_precision_score(y, s):.3f}  "
          f"Acc@median={acc:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generator", default="sdxl_turbo", choices=GENERATORS)
    ap.add_argument("--editor", default="flux_fill", choices=["flux_fill", "sdxl_inpaint"])
    ap.add_argument("--base", default="sd_3_5_large", choices=BASES)
    ap.add_argument("--data-dir", default="fakeflickr_data")
    a = ap.parse_args()
    edit = f"{a.editor}_{a.base}"

    root = download(["real", a.generator, a.base, edit], a.data_dir)
    scores = {s: {i: score_image(img) for i, img in read_split(root, s)} for s in ["real", a.generator, a.base, edit]}

    print("Test split, toy smoothness detector (replace score_image with yours):")
    evaluate(f"full image: {a.generator} vs real", scores["real"], scores[a.generator])
    evaluate(f"edit vs base: {edit} vs {a.base}", scores[a.base], scores[edit])

    # metadata: what was edited in each image
    edits = pd.read_csv(hf_hub_download(REPO, "metadata/edits.csv", repo_type="dataset"), dtype={"image_id": str})
    ex = edits[(edits.base == a.base) & (edits.split == "test")].iloc[0]
    print(f'\nExample edit {ex.image_id}: "{ex.original_phrase}" -> "{ex.new_phrase}"')
    print(f"  base: data/{a.base}/  edit: data/{edit}/  mask: data/masks/{a.base}/ (same id in every shard)")


if __name__ == "__main__":
    main()
