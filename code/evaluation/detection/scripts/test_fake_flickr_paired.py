"""Evaluate a saved ResNet50/CLIP checkpoint on the FakeFlickr test split and dump
per-image (experiment, image_id, label, score) rows, needed to pair images across
the full-image and inpainting-background tables for a paired significance test
(Wilcoxon signed-rank). The in-house training pipeline (evaluation.py) never
persisted per-image scores, only aggregate cross-model accuracy matrices.

Reuses the exact same experiment/test-split construction as training
(resnet50_wandb_pipeline.data.prepare_experiments), so the test set matches
whatever the checkpoint was originally evaluated against.

Example
-------
    python test_fake_flickr_paired.py \
        --architecture resnet50 \
        --experiment flux_1_dev__vs__real \
        --ckpt /absolute/path/to/FakeFlickr/results/standard/resnet50_20260421-032600/resnet50_detector_flux_1_dev__vs__real_20260421-032600.pth \
        --per-image-csv /tmp/flux_1_dev_check.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from resnet50_wandb_pipeline.config import PipelineConfig
from resnet50_wandb_pipeline.data import AIDetectionDataset, get_transforms, prepare_experiments
from resnet50_wandb_pipeline.modeling import get_model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--architecture", choices=["resnet50", "clip"], required=True)
    p.add_argument("--experiment", required=True,
                   help="Experiment name, e.g. flux_1_dev__vs__real "
                        "(see resnet50_wandb_pipeline.data.build_experiment_specs).")
    p.add_argument("--ckpt", type=Path, required=True, help="Path to a saved .pth state_dict.")
    p.add_argument("--per-image-csv", type=Path, required=True,
                   help="Output CSV path for per-image (experiment, image_id, label, score) rows.")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=180,
                   help="Matches PipelineConfig.random_seed default (used for the semantic "
                        "mirror/distinct split only; standard-mode test split is deterministic "
                        "regardless). Recorded for the run metadata.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    config = PipelineConfig(architecture=args.architecture)
    experiments = prepare_experiments(config)
    if args.experiment not in experiments:
        raise KeyError(f"Unknown experiment '{args.experiment}'. Available: {sorted(experiments)}")

    test_ds = experiments[args.experiment].datasets["test"]
    dataset = AIDetectionDataset(
        test_ds.file_paths, test_ds.labels,
        transform=get_transforms(phase="val", architecture=args.architecture),
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_model(args.architecture)
    state = torch.load(args.ckpt, map_location="cpu")
    model.load_state_dict(state)
    model.to(device).eval()

    per_image_rows = []
    correct = 0
    idx = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            scores = model(images).squeeze(1).cpu().numpy()
            labels_np = labels.numpy()
            for score, label in zip(scores, labels_np):
                path = test_ds.file_paths[idx]
                per_image_rows.append({
                    "experiment": args.experiment,
                    "image_id": Path(path).stem,
                    "label": int(label),
                    "score": float(score),
                })
                correct += int((score > 0.5) == (label > 0.5))
                idx += 1

    acc = correct / len(per_image_rows)
    print(f"Experiment: {args.experiment}  N: {len(per_image_rows)}  ACC: {acc*100:.2f}%")

    args.per_image_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.per_image_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["experiment", "image_id", "label", "score"])
        writer.writeheader()
        writer.writerows(per_image_rows)

    meta = {
        "script": "test_fake_flickr_paired.py",
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "architecture": args.architecture,
        "experiment": args.experiment,
        "ckpt": str(args.ckpt),
        "batch_size": args.batch_size,
        "acc": acc,
        "n_per_image_rows": len(per_image_rows),
    }
    meta_path = args.per_image_csv.with_suffix(".meta.json")
    with meta_path.open("w") as f:
        json.dump(meta, f, indent=2)
    print(f"Per-image scores written to {args.per_image_csv}")
    print(f"Run metadata written to {meta_path}")


if __name__ == "__main__":
    main()
