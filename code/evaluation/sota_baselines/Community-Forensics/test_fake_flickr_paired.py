"""Test CommunityForensics on the FakeFlickr dataset using the Flickr30k test split.

Variant of ``test_fake_flickr.py`` that additionally dumps per-image (generator,
image_id, label, score) rows to ``--per-image-csv``, needed to pair images across
the full-image and inpainting-background tables for a paired significance test
(e.g. Wilcoxon signed-rank). Writes to new output paths by default so it never
overwrites the original results.

For every generator under ``<dataset_root>/generated/<gen>/img`` this script:

  1. Filters images to the IDs listed in the Flickr30k test split.
  2. Stages them into a folder layout (``real``/``fake``) under
     ``<work_dir>/<gen>``. Real images come from ``<dataset_root>/real``
     (or ``real_rescaled`` for the ``flux_fill_real_rescaled`` generator,
     which was conditioned on the rescaled reals).
  3. Loads the CommunityForensics ViT classifier (from Hugging Face or a
     local checkpoint) and reports ACC / AP / R_ACC / F_ACC per generator.

Results are written as one CSV row per generator.

Reported as the Community Forensics (CommFor) column of "Baseline evaluation / Inpainting detection"
(main paper, Table 5); the per-image scores feed the paired Wilcoxon tests in
"Statistical significance tests" (supplementary material).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import sys
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image
from sklearn.metrics import accuracy_score, average_precision_score
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from models import ViTClassifier  # noqa: E402

DEFAULT_GENERATORS = [
    "sd_1_5",
    "sdxl_turbo",
    "flux_1_dev",
    "sd_3_5_large",
    "z_image_turbo",
    "flux_fill_flux_1_dev",
    "flux_fill_sd_3_5_large",
    "flux_fill_real_rescaled",
]

# Generators conditioned on the rescaled-real source images.
# For these the matching "real" is the rescaled PNG, not the original JPG.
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


def stage_split(
    dataset_root: Path,
    stage_root: Path,
    generator: str,
    test_ids: list[str],
    real_dirname_override: str | None = None,
) -> tuple[Path, Path, int]:
    """Symlink real/fake test images into real/fake folders."""

    if real_dirname_override is not None:
        real_dirname = real_dirname_override
    else:
        real_dirname = "real_rescaled" if generator in RESCALED_REAL_GENS else "real"
    real_src = dataset_root / real_dirname
    fake_src = dataset_root / "generated" / generator / "img"
    if not fake_src.is_dir():
        raise FileNotFoundError(f"Generator folder not found: {fake_src}")

    gen_stage = stage_root / generator
    real_stage = gen_stage / "real"
    fake_stage = gen_stage / "fake"
    if gen_stage.exists():
        shutil.rmtree(gen_stage)
    real_stage.mkdir(parents=True, exist_ok=True)
    fake_stage.mkdir(parents=True, exist_ok=True)

    matched = 0
    for img_id in test_ids:
        real_img = find_image(real_src, img_id)
        fake_img = find_image(fake_src, img_id)
        if real_img is None or fake_img is None:
            continue
        os.symlink(real_img, real_stage / real_img.name)
        os.symlink(fake_img, fake_stage / fake_img.name)
        matched += 1

    if matched == 0:
        raise RuntimeError(
            f"No test-split images matched for generator '{generator}' "
            f"(real_src={real_src}, fake_src={fake_src})"
        )
    return real_stage, fake_stage, matched


def get_transform(input_size: int) -> transforms.Compose:
    # Matches dataloader.determine_resize_crop_sizes + the val transform.
    if input_size == 384:
        resize_size, crop_size = 440, 384
    elif input_size == 224:
        resize_size, crop_size = 256, 224
    else:
        raise ValueError(f"Unsupported input_size: {input_size}")
    return transforms.Compose([
        transforms.Resize(resize_size),
        transforms.CenterCrop(crop_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def equalize_format(img: Image.Image, jpeg_quality: int) -> Image.Image:
    """Re-encode ``img`` to JPEG in memory to remove the file-format confound.

    Real images arrive as JPEG, fully-synthetic fakes as WebP and inpainting
    fakes as PNG. A classifier can trivially separate those formats instead of
    learning generative artifacts. Re-encoding every image (real and fake) to a
    single JPEG quality equalizes the format, matching the FreqNet/NPR/AIDE
    FakeFlickr harnesses. Aspect ratio is preserved; resolution is left to the
    model's native Resize/CenterCrop transform.
    """
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=jpeg_quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def classify_folder(
    model: torch.nn.Module,
    folder: Path,
    label: int,
    transform: transforms.Compose,
    device: torch.device,
    batch_size: int,
    jpeg_quality: int | None = None,
) -> tuple[list[float], list[int], list[str]]:
    files = sorted([p for p in folder.iterdir() if p.is_file()])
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

    for path in tqdm(files, desc=f"  classify {folder.parent.name}/{folder.name}",
                     dynamic_ncols=True, leave=False):
        try:
            img = Image.open(path).convert("RGB")
            if jpeg_quality is not None:
                img = equalize_format(img, jpeg_quality)
        except Exception as exc:  # corrupt / unreadable
            print(f"  skip {path}: {exc}")
            continue
        batch.append(transform(img))
        ids.append(path.stem)
        if len(batch) >= batch_size:
            flush(batch)
            batch = []
    flush(batch)
    return probs, labels, ids


def evaluate_generator(
    model: torch.nn.Module,
    gen_dir: Path,
    transform: transforms.Compose,
    device: torch.device,
    batch_size: int,
    jpeg_quality: int | None = None,
) -> tuple[dict[str, float], list[dict]]:
    real_probs, real_labels, real_ids = classify_folder(
        model, gen_dir / "real", 0, transform, device, batch_size, jpeg_quality,
    )
    fake_probs, fake_labels, fake_ids = classify_folder(
        model, gen_dir / "fake", 1, transform, device, batch_size, jpeg_quality,
    )

    y_true = np.array(real_labels + fake_labels)
    y_pred = np.array(real_probs + fake_probs)

    metrics = {
        "ACC": float(accuracy_score(y_true, y_pred > 0.5)),
        "AP": float(average_precision_score(y_true, y_pred)),
        "R_ACC": float(accuracy_score(y_true[y_true == 0], y_pred[y_true == 0] > 0.5)),
        "F_ACC": float(accuracy_score(y_true[y_true == 1], y_pred[y_true == 1] > 0.5)),
        "N_real": int((y_true == 0).sum()),
        "N_fake": int((y_true == 1).sum()),
    }
    per_image = (
        [{"image_id": i, "label": 0, "score": p} for i, p in zip(real_ids, real_probs)]
        + [{"image_id": i, "label": 1, "score": p} for i, p in zip(fake_ids, fake_probs)]
    )
    return metrics, per_image


def load_model(args: argparse.Namespace, device: torch.device) -> torch.nn.Module:
    model = ViTClassifier(
        model_size=args.model_size,
        input_size=args.input_size,
        patch_size=args.patch_size,
        freeze_backbone=False,
        device=str(device),
        dtype=torch.float32,
    ).to(device)

    if args.ckpt_path is not None:
        if not args.ckpt_path.is_file():
            raise FileNotFoundError(f"--ckpt-path not found: {args.ckpt_path}")
        ckpt = torch.load(args.ckpt_path, map_location="cpu")
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        if list(state.keys())[0].startswith("_orig_mod"):
            state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
        model.load_state_dict(state)
        print(f"Loaded checkpoint from {args.ckpt_path}")
    else:
        model = model.from_pretrained(args.hf_model_repo).to(device)
        print(f"Loaded model weights from Hugging Face: {args.hf_model_repo}")

    model.eval()
    return model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset-root", type=Path,
                   default=Path("/absolute/path/to/FakeFlickr/data/fake-flickr"),
                   help="Root of the fake-flickr dataset.")
    p.add_argument("--test-split", type=Path,
                   default=Path("/absolute/path/to/FakeFlickr/data/flickr30k_entities/test.txt"),
                   help="File with one Flickr30k image ID per line (the test split).")
    p.add_argument("--hf-model-repo", default="OwensLab/commfor-model-224",
                   help="Hugging Face repo for the CommunityForensics ViT classifier.")
    p.add_argument("--ckpt-path", type=Path, default=None,
                   help="Local checkpoint path (.pt). Overrides --hf-model-repo when set.")
    p.add_argument("--generators", nargs="+", default=DEFAULT_GENERATORS,
                   help=f"Generator subdirs to evaluate (default: {DEFAULT_GENERATORS}).")
    p.add_argument("--work-dir", type=Path,
                   default=REPO_ROOT / "data" / "fake_flickr",
                   help="Where to stage symlinks to real/fake test images.")
    p.add_argument("--results-csv", type=Path,
                   default=REPO_ROOT / "data" / "results" / "fake_flickr_commfor_paired_check.csv",
                   help="Output CSV path (aggregate, one row per generator). "
                        "Defaults to a new file so the original results are never overwritten.")
    p.add_argument("--per-image-csv", type=Path,
                   default=REPO_ROOT / "data" / "results" / "fake_flickr_commfor_per_image.csv",
                   help="Output CSV path for per-image (generator, image_id, label, score) rows.")
    p.add_argument("--seed", type=int, default=0,
                   help="Seed for torch/numpy/random. Inference is otherwise deterministic "
                        "(fixed weights, no augmentation, sorted file order); recorded for "
                        "the run metadata regardless.")
    p.add_argument("--model-size", default="small", choices=["small", "tiny"],
                   help="Must match the loaded checkpoint.")
    p.add_argument("--input-size", type=int, default=224, choices=[224, 384],
                   help="Must match the loaded checkpoint.")
    p.add_argument("--patch-size", type=int, default=16, choices=[16, 32],
                   help="Must match the loaded checkpoint.")
    p.add_argument("--batch-size", type=int, default=64,
                   help="Batch size for the classifier.")
    p.add_argument("--real-dirname", type=str, default=None,
                   help="Override the real-image source directory for ALL generators "
                        "(e.g. 'real' to score flux_fill_real_rescaled against the "
                        "original reals instead of real_rescaled).")
    p.add_argument("--jpeg-quality", type=int, default=None,
                   help="If set, re-encode every real and fake image to JPEG at "
                        "this quality in memory before classification, removing "
                        "the real-JPG vs fake-WebP/PNG format confound "
                        "(matches the FreqNet/NPR/AIDE harnesses; use 90).")
    p.add_argument("--debug", action="store_true",
                   help="Debug mode: only run on --debug-samples images per set.")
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

    if not args.test_split.is_file():
        raise FileNotFoundError(f"--test-split not found: {args.test_split}")

    test_ids = read_test_ids(args.test_split)
    print(f"Loaded {len(test_ids)} test IDs from {args.test_split}")
    if args.debug:
        test_ids = test_ids[: args.debug_samples]
        print(f"[DEBUG] truncated to {len(test_ids)} IDs")

    stage_root = args.work_dir / "stage"
    stage_root.mkdir(parents=True, exist_ok=True)
    args.results_csv.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args, device)
    transform = get_transform(args.input_size)

    rows: list[dict] = []
    per_image_rows: list[dict] = []
    for gen in args.generators:
        print(f"\n=== {gen} ===")
        _, _, matched = stage_split(
            args.dataset_root, stage_root, gen, test_ids,
            real_dirname_override=args.real_dirname,
        )
        print(f"  staged {matched} real/fake pairs")

        metrics, per_image = evaluate_generator(
            model, stage_root / gen, transform, device, args.batch_size,
            args.jpeg_quality,
        )
        print(f"  {gen}: " + " ".join(
            f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
            for k, v in metrics.items()
        ))
        rows.append({"generator": gen, **metrics})
        for r in per_image:
            per_image_rows.append({"generator": gen, **r})

    fieldnames = ["generator", "ACC", "AP", "R_ACC", "F_ACC", "N_real", "N_fake"]
    with args.results_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nResults written to {args.results_csv}")

    args.per_image_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.per_image_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["generator", "image_id", "label", "score"])
        writer.writeheader()
        writer.writerows(per_image_rows)

    meta = {
        "script": "test_fake_flickr_paired.py",
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "hf_model_repo": args.hf_model_repo,
        "ckpt_path": str(args.ckpt_path) if args.ckpt_path else None,
        "model_size": args.model_size,
        "input_size": args.input_size,
        "patch_size": args.patch_size,
        "batch_size": args.batch_size,
        "jpeg_quality": args.jpeg_quality,
        "real_dirname_override": args.real_dirname,
        "generators": args.generators,
        "dataset_root": str(args.dataset_root),
        "test_split": str(args.test_split),
        "work_dir": str(args.work_dir),
        "n_per_image_rows": len(per_image_rows),
    }
    meta_path = args.per_image_csv.with_suffix(".meta.json")
    with meta_path.open("w") as f:
        json.dump(meta, f, indent=2)
    print(f"Per-image scores written to {args.per_image_csv}")
    print(f"Run metadata (seed, etc.) written to {meta_path}")


if __name__ == "__main__":
    main()
