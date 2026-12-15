"""Evaluate FreqNet on the FakeFlickr dataset using the Flickr30k test split.

Variant of ``test_fake_flickr.py`` that additionally dumps per-image (generator,
image_id, label, score) rows to ``--per-image-csv``, needed to pair images across
the full-image and inpainting-background tables for a paired significance test
(e.g. Wilcoxon signed-rank). Writes to new output paths by default so it never
overwrites the original results.

FreqNet is a *trained* binary detector that runs directly on RGB images: it emits
a single logit per image, sigmoid -> threshold 0.5, with ``real=0 / fake=1``.
Unlike DIRE (diffusion reconstruction + classifier) or AEROBLADE (training-free
reconstruction distance), there is no reconstruction stage -- so this script is
just the classifier pass over the FakeFlickr test split.

For every generator under ``<dataset_root>/generated/<gen>/img`` this script:

  1. Filters images to the IDs listed in the Flickr30k test split.
  2. Equalizes each real and fake image to the same resolution (``load_size``) and
     format (JPEG q90) *in memory*, removing the real-JPG vs fake-WebP/PNG
     confound that a frequency-domain detector would otherwise trivially exploit.
     Real images come from ``<dataset_root>/real`` (or ``real_rescaled`` for the
     ``flux_fill_real_rescaled`` generator, which was conditioned on the rescaled
     reals). Real probabilities are computed once per source and shared.
  3. Classifies the equalized images with FreqNet and reports
     ACC / AP / R_ACC / F_ACC per generator (threshold 0.5).

Results are written as one CSV row per generator.

FreqNet's ``__init__`` allocates several parameters directly on CUDA, so a GPU is
required to build and run the model.

Reported as the FreqNet column of "Baseline evaluation / Inpainting detection"
(main paper, Table 5); the per-image scores feed the paired Wilcoxon tests in
"Statistical significance tests" (supplementary material).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from PIL import Image, ImageFile
from sklearn.metrics import accuracy_score, average_precision_score
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from networks.freqnet import freqnet  # noqa: E402

# FreqNet's ImageFolder loader sets this; some FakeFlickr JPEGs are truncated.
ImageFile.LOAD_TRUNCATED_IMAGES = True

# ImageNet normalization used by FreqNet's eval transform (data/datasets.py).
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]

DEFAULT_GENERATORS = [
    "sd_1_5",
    "sd_3_5_large",
    "sdxl_turbo",
    "z_image_turbo",
    "flux_1_dev",
    "flux_fill_flux_1_dev",
    "flux_fill_sd_3_5_large",
    "flux_fill_real_rescaled",
]

# Generators that were conditioned on the rescaled-real source images.
# For these, the matching "real" is the rescaled PNG, not the original JPG.
RESCALED_REAL_GENS = {"flux_fill_real_rescaled"}


def read_test_ids(split_file: Path) -> list[str]:
    with split_file.open("r") as f:
        ids = [line.strip() for line in f if line.strip()]
    if not ids:
        raise RuntimeError(f"Test split is empty: {split_file}")
    return ids


def find_image(dirpath: Path, stem: str) -> Path | None:
    for ext in (".jpg", ".jpeg", ".png", ".webp", ".JPEG"):
        cand = dirpath / f"{stem}{ext}"
        if cand.exists():
            return cand
    return None


def equalize(img: Image.Image, load_size: int, jpeg_quality: int) -> Image.Image:
    """Force ``img`` to a fixed resolution and JPEG format.

    Resizes to ``load_size`` x ``load_size`` and re-encodes to JPEG q90 in memory so
    that every real and fake image is identical in resolution and format before it
    reaches FreqNet -- otherwise the real-JPG vs fake-WebP/PNG difference is a
    frequency-domain giveaway rather than a genuine generation artifact.
    """
    img = img.resize((load_size, load_size), Image.BICUBIC)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=jpeg_quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def classify_folder(
    model: torch.nn.Module,
    src_dir: Path,
    label: int,
    test_ids: list[str],
    load_size: int,
    crop_size: int,
    no_crop: bool,
    jpeg_quality: int,
    device: torch.device,
    batch_size: int,
) -> tuple[list[float], list[int], list[str]]:
    """Return (sigmoid probabilities, labels, image_ids) for the test-split images in ``src_dir``."""
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Source folder not found: {src_dir}")

    # Resolution is already fixed by equalize(); here we only crop (optional),
    # tensor-ize and normalize -- matching FreqNet's eval transform.
    post = [transforms.CenterCrop(crop_size)] if not no_crop else []
    post += [transforms.ToTensor(), transforms.Normalize(NORM_MEAN, NORM_STD)]
    trans = transforms.Compose(post)

    probs: list[float] = []
    labels: list[int] = []
    ids: list[str] = []
    batch: list[torch.Tensor] = []

    def flush(batch_tensors: list[torch.Tensor]) -> None:
        if not batch_tensors:
            return
        x = torch.stack(batch_tensors).to(device)
        with torch.no_grad():
            out = model(x).sigmoid().flatten().cpu().numpy().tolist()
        probs.extend(out)
        labels.extend([label] * len(out))

    n = 0
    for img_id in tqdm(test_ids, desc=f"  classify {src_dir.name}",
                       dynamic_ncols=True, leave=False):
        path = find_image(src_dir, img_id)
        if path is None:
            continue
        try:
            img = Image.open(path).convert("RGB")
            img = equalize(img, load_size, jpeg_quality)
        except Exception as exc:  # corrupt / unreadable
            print(f"  skip {path}: {exc}")
            continue
        batch.append(trans(img))
        ids.append(img_id)
        n += 1
        if len(batch) >= batch_size:
            flush(batch)
            batch = []
    flush(batch)
    if n == 0:
        raise RuntimeError(f"No test-split images matched under {src_dir}")
    return probs, labels, ids


def evaluate_generator(
    real_probs: list[float],
    real_labels: list[int],
    fake_probs: list[float],
    fake_labels: list[int],
) -> dict[str, float]:
    y_true = np.array(real_labels + fake_labels)
    y_pred = np.array(real_probs + fake_probs)
    return {
        "ACC": float(accuracy_score(y_true, y_pred > 0.5)),
        "AP": float(average_precision_score(y_true, y_pred)),
        "R_ACC": float(accuracy_score(y_true[y_true == 0], y_pred[y_true == 0] > 0.5)),
        "F_ACC": float(accuracy_score(y_true[y_true == 1], y_pred[y_true == 1] > 0.5)),
        "N_real": int((y_true == 0).sum()),
        "N_fake": int((y_true == 1).sum()),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--dataset-root", type=Path,
                   default=Path("/absolute/path/to/FakeFlickr/data/fake-flickr"),
                   help="Root of the fake-flickr dataset.")
    p.add_argument("--test-split", type=Path,
                   default=Path("/absolute/path/to/FakeFlickr/data/flickr30k_entities/test.txt"),
                   help="File with one Flickr30k image ID per line (the test split).")
    p.add_argument("--ckpt", type=Path,
                   default=REPO_ROOT / "4-classes-freqnet-v2.pth",
                   help="Path to the trained FreqNet checkpoint (raw state_dict).")
    p.add_argument("--generators", nargs="+", default=DEFAULT_GENERATORS,
                   help=f"Generator subdirs to evaluate (default: {DEFAULT_GENERATORS}).")
    p.add_argument("--results-csv", type=Path,
                   default=REPO_ROOT / "data" / "results" / "fake_flickr_freqnet_paired_check.csv",
                   help="Output CSV path (aggregate). Defaults to a new file so the "
                        "original results are never overwritten.")
    p.add_argument("--per-image-csv", type=Path,
                   default=REPO_ROOT / "data" / "results" / "fake_flickr_freqnet_per_image.csv",
                   help="Output CSV path for per-image (generator, image_id, label, score) rows.")
    p.add_argument("--seed", type=int, default=0,
                   help="Seed for torch/numpy/random. Inference is otherwise deterministic "
                        "(fixed weights, no augmentation, fixed id order); recorded for "
                        "the run metadata regardless.")
    p.add_argument("--load-size", type=int, default=256,
                   help="Size images are resized to (FreqNet loadSize).")
    p.add_argument("--crop-size", type=int, default=224,
                   help="Center-crop size fed to FreqNet (FreqNet cropSize).")
    p.add_argument("--no-crop", action="store_true",
                   help="Skip the center crop and feed the full load-size image "
                        "(matches FreqNet's ForenSynths test config).")
    p.add_argument("--jpeg-quality", type=int, default=90,
                   help="JPEG quality for in-memory format equalization.")
    p.add_argument("--batch-size", type=int, default=32,
                   help="Batch size for the classifier.")
    p.add_argument("--debug", action="store_true",
                   help="Debug mode: only run on --debug-samples images per set "
                        "to smoke-test the pipeline.")
    p.add_argument("--debug-samples", type=int, default=10,
                   help="Number of test IDs to keep in --debug mode.")
    return p.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "FreqNet allocates parameters on CUDA in its constructor; a GPU is "
            "required to build and run the model.")
    if not args.ckpt.is_file():
        raise FileNotFoundError(f"--ckpt not found: {args.ckpt}")
    if not args.test_split.is_file():
        raise FileNotFoundError(f"--test-split not found: {args.test_split}")

    test_ids = read_test_ids(args.test_split)
    print(f"Loaded {len(test_ids)} test IDs from {args.test_split}")
    if args.debug:
        test_ids = test_ids[: args.debug_samples]
        print(f"[DEBUG] truncated to {len(test_ids)} IDs")

    args.results_csv.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda")
    print(f"Loading FreqNet from {args.ckpt}")
    model = freqnet(num_classes=1)
    state = torch.load(args.ckpt, map_location="cpu")
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    model.load_state_dict(state, strict=True)
    model.to(device).eval()

    def classify(src_dir: Path, label: int) -> tuple[list[float], list[int], list[str]]:
        return classify_folder(
            model, src_dir, label, test_ids,
            load_size=args.load_size, crop_size=args.crop_size,
            no_crop=args.no_crop, jpeg_quality=args.jpeg_quality,
            device=device, batch_size=args.batch_size,
        )

    # Reals are shared across all generators that use the same real source, so we
    # classify them once per source: "real" for normal generators, "real_rescaled"
    # for the rescaled-real generator.
    real_sources = {("real_rescaled" if g in RESCALED_REAL_GENS else "real")
                    for g in args.generators}
    shared_real: dict[str, tuple[list[float], list[int], list[str]]] = {}
    for rn in sorted(real_sources):
        print(f"\n=== shared reals: {rn} ===")
        shared_real[rn] = classify(args.dataset_root / rn, 0)
        print(f"  classified {len(shared_real[rn][0])} real images ({rn})")

    rows: list[dict] = []
    per_image_rows: list[dict] = []
    for gen in args.generators:
        print(f"\n=== {gen} ===")
        rn = "real_rescaled" if gen in RESCALED_REAL_GENS else "real"
        real_probs, real_labels, real_ids = shared_real[rn]
        fake_probs, fake_labels, fake_ids = classify(
            args.dataset_root / "generated" / gen / "img", 1)
        print(f"  classified {len(fake_probs)} fake images")

        for i, s in zip(real_ids, real_probs):
            per_image_rows.append({"generator": gen, "image_id": i, "label": 0, "score": s})
        for i, s in zip(fake_ids, fake_probs):
            per_image_rows.append({"generator": gen, "image_id": i, "label": 1, "score": s})

        metrics = evaluate_generator(real_probs, real_labels, fake_probs, fake_labels)
        print(f"  {gen}: " + " ".join(
            f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
            for k, v in metrics.items()))
        rows.append({"generator": gen, **metrics})

    args.per_image_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.per_image_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["generator", "image_id", "label", "score"])
        writer.writeheader()
        writer.writerows(per_image_rows)

    meta = {
        "script": "test_fake_flickr_paired.py",
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "ckpt": str(args.ckpt),
        "load_size": args.load_size,
        "crop_size": args.crop_size,
        "no_crop": args.no_crop,
        "jpeg_quality": args.jpeg_quality,
        "batch_size": args.batch_size,
        "generators": args.generators,
        "dataset_root": str(args.dataset_root),
        "test_split": str(args.test_split),
        "n_per_image_rows": len(per_image_rows),
    }
    meta_path = args.per_image_csv.with_suffix(".meta.json")
    with meta_path.open("w") as f:
        json.dump(meta, f, indent=2)
    print(f"Per-image scores written to {args.per_image_csv}")
    print(f"Run metadata (seed, etc.) written to {meta_path}")

    fieldnames = ["generator", "ACC", "AP", "R_ACC", "F_ACC", "N_real", "N_fake"]
    with args.results_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nResults written to {args.results_csv}")


if __name__ == "__main__":
    main()
