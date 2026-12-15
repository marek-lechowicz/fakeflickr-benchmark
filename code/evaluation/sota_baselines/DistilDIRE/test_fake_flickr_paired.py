"""Evaluate DistilDIRE on the FakeFlickr dataset using the Flickr30k test split.

Variant of ``test_fake_flickr.py`` that additionally dumps per-image (generator,
image_id, label, score) rows to ``--per-image-csv``, needed to pair images across
the full-image and inpainting-background tables for a paired significance test
(e.g. Wilcoxon signed-rank). Writes to new output paths by default so it never
overwrites the original results.

This is the DistilDIRE counterpart to ``DIRE/test_fake_flickr.py``. For every
generator under ``<dataset_root>/generated/<gen>/img`` it:

  1. Filters images to the IDs listed in the Flickr30k test split.
  2. Preprocesses each image to a 256x256, [-1, 1] tensor.
  3. Computes the first-step DDIM-inversion noise ``eps`` with the unconditional
     ImageNet ADM diffusion model (``models/256x256-adm.pt``).
  4. Runs the DistilDIRE student classifier on ``concat(img, eps)`` and reports
     ACC / AP / R_ACC / F_ACC.

Unlike DIRE, DistilDIRE never materialises a full DIRE reconstruction map: it only
needs a single reverse step (``eps``), so the whole benchmark is one self-contained,
GPU-resident loop (no staging/symlinks/subprocess). See ``custommodel.py`` for the
reference single-image inference this mirrors.

Real images are shared across every generator that uses the same real source, so
their (per-protocol) predictions are computed once and reused.

Two preprocessing protocols are supported (``--protocols``):

  * ``distildire`` -- the native serving transform (custommodel.py / the dataset):
    ``Resize(256, antialias) + CenterCrop(256)`` on a ``TF.to_tensor()*2-1`` image.
    No JPEG equalization.
  * ``fakeflickr`` -- the transferable part of the FakeFlickr eval protocol
    (resnet50_wandb_pipeline/data.py): ``cv2`` decode, JPEG-q90 re-encode of any
    non-JPEG input (removes the real-JPEG vs fake-PNG/WebP format confound),
    ``SmallestMaxSize(256) + CenterCrop(256)``.

Note: the DistilDIRE student was trained on ``[-1, 1]`` ``img (+) eps`` and the ADM
model requires 256x256, ``[-1, 1]`` input, so the FakeFlickr protocol's ImageNet
``Normalize`` and 224 crop are intentionally NOT applied here -- on this dataset the
meaningful difference between the two protocols is the JPEG-q90 equalization.

Results are written as one CSV row per (protocol, generator).

Reported as the DistilDIRE column of "Baseline evaluation / Inpainting detection"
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
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from PIL import Image, ImageFile
from sklearn.metrics import accuracy_score, average_precision_score
from tqdm import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from guided_diffusion.compute_dire_eps import (  # noqa: E402
    dire_get_first_step_noise,
    create_dicts_for_static_init,
)
from guided_diffusion.guided_diffusion.script_util import (  # noqa: E402
    create_model_and_diffusion,
    model_and_diffusion_defaults,
    dict_parse,
)
from networks.distill_model import DistilDIRE, DistilDIREOnlyEPS  # noqa: E402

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

# Generators conditioned on the rescaled-real source images: the matching "real"
# is the rescaled PNG, not the original JPG.
RESCALED_REAL_GENS = {"flux_fill_real_rescaled"}

IMG_SIZE = 256

DEFAULT_CKPT_URL = (
    "https://huggingface.co/yevvonlim/distildire/resolve/main/"
    "imagenet-distil-dire-11e.pth"
)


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


def list_test_images(src_dir: Path, test_ids: list[str]) -> list[Path]:
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Source folder not found: {src_dir}")
    paths = [img for img_id in test_ids if (img := find_image(src_dir, img_id)) is not None]
    if not paths:
        raise RuntimeError(f"No test-split images matched under {src_dir}")
    return paths


# ---------------------------------------------------------------------------
# Preprocessing protocols -> 256x256, [-1, 1] tensor
# ---------------------------------------------------------------------------
_DISTILDIRE_TRANS = transforms.Compose([
    transforms.Resize(IMG_SIZE, antialias=True),
    transforms.CenterCrop((IMG_SIZE, IMG_SIZE)),
])


def preprocess_distildire(path: Path) -> torch.Tensor:
    """Native DistilDIRE serving transform (custommodel.py / the dataset)."""
    img = Image.open(path).convert("RGB")
    img = TF.to_tensor(img) * 2 - 1
    return _DISTILDIRE_TRANS(img)


def _center_crop(arr: np.ndarray, size: int) -> np.ndarray:
    crop_y = (arr.shape[0] - size) // 2
    crop_x = (arr.shape[1] - size) // 2
    return arr[crop_y: crop_y + size, crop_x: crop_x + size]


def preprocess_fakeflickr(path: Path) -> torch.Tensor:
    """FakeFlickr eval protocol (resnet50_wandb_pipeline/data.py), adapted to the
    256x256 [-1, 1] input the ADM model / DistilDIRE student require.

    JPEG-q90 equalization of non-JPEG inputs + SmallestMaxSize(256) + CenterCrop(256).
    The ImageNet Normalize and 224 crop from data.py are intentionally dropped.
    """
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Failed to load image: {path}")
    # Equalize format bias: re-encode lossless (PNG/WebP) inputs to JPEG q90.
    if not str(path).lower().endswith((".jpg", ".jpeg")):
        ok, enc = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if ok:
            image = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # SmallestMaxSize(max_size=256): resize so the shortest side is 256.
    h, w = image.shape[:2]
    scale = IMG_SIZE / min(h, w)
    if scale != 1.0:
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        image = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=interp)
    image = _center_crop(image, IMG_SIZE)

    arr = image.astype(np.float32) / 127.5 - 1.0
    return torch.from_numpy(np.transpose(arr, (2, 0, 1)))


PREPROCESSORS = {
    "distildire": preprocess_distildire,
    "fakeflickr": preprocess_fakeflickr,
}


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict_paths(
    model: torch.nn.Module,
    adm_model: torch.nn.Module,
    diffusion,
    adm_args: dict,
    variant: str,
    paths: list[Path],
    preprocess,
    device: torch.device,
    batch_size: int,
    desc: str,
) -> tuple[list[float], list[Path]]:
    """Return (fake-probability, path) for each readable image in ``paths``."""
    probs: list[float] = []
    used_paths: list[Path] = []
    batch: list[torch.Tensor] = []
    batch_paths: list[Path] = []

    def flush(tensors: list[torch.Tensor], tensor_paths: list[Path]) -> None:
        if not tensors:
            return
        img = torch.stack(tensors).to(device)
        eps = dire_get_first_step_noise(img, adm_model, diffusion, adm_args, device)
        if variant == "DistilDIREOnlyEPS":
            logit = model(eps)["logit"]
        else:
            logit = model(img, eps)["logit"]
        probs.extend(logit.sigmoid().flatten().cpu().numpy().tolist())
        used_paths.extend(tensor_paths)

    for path in tqdm(paths, desc=desc, dynamic_ncols=True, leave=False):
        try:
            batch.append(preprocess(path))
        except Exception as exc:  # corrupt / unreadable
            print(f"  skip {path}: {exc}")
            continue
        batch_paths.append(path)
        if len(batch) >= batch_size:
            flush(batch, batch_paths)
            batch, batch_paths = [], []
    flush(batch, batch_paths)
    return probs, used_paths


def compute_metrics(real_probs: list[float], fake_probs: list[float]) -> dict[str, float]:
    y_true = np.array([0] * len(real_probs) + [1] * len(fake_probs))
    y_pred = np.array(real_probs + fake_probs)
    return {
        "ACC": float(accuracy_score(y_true, y_pred > 0.5)),
        "AP": float(average_precision_score(y_true, y_pred)),
        "R_ACC": float(accuracy_score(y_true[y_true == 0], y_pred[y_true == 0] > 0.5)),
        "F_ACC": float(accuracy_score(y_true[y_true == 1], y_pred[y_true == 1] > 0.5)),
        "N_real": int((y_true == 0).sum()),
        "N_fake": int((y_true == 1).sum()),
    }


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
def load_adm(diffusion_ckpt: Path):
    args = create_dicts_for_static_init()
    args["timestep_respacing"] = "ddim20"
    args["model_path"] = str(diffusion_ckpt)
    adm_model, diffusion = create_model_and_diffusion(
        **dict_parse(args, model_and_diffusion_defaults().keys())
    )
    adm_model.load_state_dict(torch.load(args["model_path"], map_location="cpu"))
    adm_model.cuda()
    # Keep fp32: matches compute_dire_eps.py __main__ ("not deterministic output
    # using fp16") and avoids a float/half mismatch with our fp32 image tensors.
    adm_model.eval()
    return adm_model, diffusion, args


def load_classifier(variant: str, ckpt: Path, device: torch.device) -> torch.nn.Module:
    model = (DistilDIREOnlyEPS if variant == "DistilDIREOnlyEPS" else DistilDIRE)("cuda")
    state = torch.load(ckpt, map_location="cpu")
    if "model" in state:
        state = state["model"]
    state = {k.replace("module.", ""): v for k, v in state.items()}
    model.load_state_dict(state)
    model.to(device).eval()
    return model


def ensure_ckpt(ckpt: Path, url: str) -> Path:
    if ckpt.is_file():
        return ckpt
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    print(f"Classifier checkpoint not found at {ckpt}; downloading from {url}")
    torch.hub.download_url_to_file(url, str(ckpt))
    return ckpt


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset-root", type=Path,
                   default=Path("/absolute/path/to/FakeFlickr/data/fake-flickr"),
                   help="Root of the fake-flickr dataset.")
    p.add_argument("--test-split", type=Path,
                   default=Path("/absolute/path/to/FakeFlickr/data/flickr30k_entities/test.txt"),
                   help="File with one Flickr30k image ID per line (the test split).")
    p.add_argument("--ckpt", type=Path, default=REPO_ROOT / "models" / "imagenet-distil-dire-11e.pth",
                   help="DistilDIRE student checkpoint (.pth). Auto-downloaded if missing.")
    p.add_argument("--ckpt-url", default=DEFAULT_CKPT_URL,
                   help="URL to fetch --ckpt from when it is not present locally.")
    p.add_argument("--diffusion-ckpt", type=Path, default=REPO_ROOT / "models" / "256x256-adm.pt",
                   help="Unconditional ImageNet ADM diffusion checkpoint.")
    p.add_argument("--variant", choices=["DistilDIRE", "DistilDIREOnlyEPS"], default="DistilDIRE",
                   help="Student architecture (must match the checkpoint).")
    p.add_argument("--generators", nargs="+", default=DEFAULT_GENERATORS,
                   help=f"Generator subdirs to evaluate (default: {DEFAULT_GENERATORS}).")
    p.add_argument("--protocols", nargs="+", choices=list(PREPROCESSORS.keys()),
                   default=list(PREPROCESSORS.keys()),
                   help="Preprocessing protocol(s) to run.")
    p.add_argument("--results-csv", type=Path,
                   default=REPO_ROOT / "data" / "results" / "fake_flickr_distildire_paired_check.csv",
                   help="Output CSV path (aggregate). Defaults to a new file so the "
                        "original results are never overwritten.")
    p.add_argument("--per-image-csv", type=Path,
                   default=REPO_ROOT / "data" / "results" / "fake_flickr_distildire_per_image.csv",
                   help="Output CSV path for per-image (generator, image_id, label, score) rows.")
    p.add_argument("--per-image-protocol", choices=list(PREPROCESSORS.keys()),
                   default="fakeflickr",
                   help="Which --protocols run to dump per-image rows for (matches the "
                        "paper's format-equalized zero-shot protocol).")
    p.add_argument("--seed", type=int, default=0,
                   help="Seed for torch/numpy/random. Inference is otherwise deterministic "
                        "(fixed weights, no augmentation, fixed path order); recorded for "
                        "the run metadata regardless.")
    p.add_argument("--batch-size", type=int, default=16,
                   help="Batch size for the eps step + classifier.")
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

    if not args.diffusion_ckpt.is_file():
        raise FileNotFoundError(f"--diffusion-ckpt not found: {args.diffusion_ckpt}")
    if not args.test_split.is_file():
        raise FileNotFoundError(f"--test-split not found: {args.test_split}")
    ensure_ckpt(args.ckpt, args.ckpt_url)

    test_ids = read_test_ids(args.test_split)
    print(f"Loaded {len(test_ids)} test IDs from {args.test_split}")
    if args.debug:
        test_ids = test_ids[: args.debug_samples]
        print(f"[DEBUG] truncated to {len(test_ids)} IDs")

    args.results_csv.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Loading ADM diffusion model from {args.diffusion_ckpt}")
    adm_model, diffusion, adm_args = load_adm(args.diffusion_ckpt)
    print(f"Loading DistilDIRE classifier ({args.variant}) from {args.ckpt}")
    model = load_classifier(args.variant, args.ckpt, device)

    # Which real sources are needed (shared across generators).
    real_sources = sorted({("real_rescaled" if g in RESCALED_REAL_GENS else "real")
                           for g in args.generators})

    def run(paths: list[Path], preprocess, desc: str) -> tuple[list[float], list[Path]]:
        return predict_paths(model, adm_model, diffusion, adm_args, args.variant,
                             paths, preprocess, device, args.batch_size, desc)

    rows: list[dict] = []
    per_image_rows: list[dict] = []
    for protocol in args.protocols:
        preprocess = PREPROCESSORS[protocol]
        print(f"\n########## protocol: {protocol} ##########")

        # Reals: computed once per real source per protocol.
        real_probs: dict[str, list[float]] = {}
        real_paths: dict[str, list[Path]] = {}
        for rn in real_sources:
            paths = list_test_images(args.dataset_root / rn, test_ids)
            print(f"  reals [{rn}]: {len(paths)} images")
            real_probs[rn], real_paths[rn] = run(paths, preprocess, f"[{protocol}] reals/{rn}")

        for gen in args.generators:
            rn = "real_rescaled" if gen in RESCALED_REAL_GENS else "real"
            paths = list_test_images(args.dataset_root / "generated" / gen / "img", test_ids)
            print(f"  {gen}: {len(paths)} fake images (vs {rn})")
            fake_probs, fake_paths = run(paths, preprocess, f"[{protocol}] {gen}")

            metrics = compute_metrics(real_probs[rn], fake_probs)
            print(f"  {protocol}/{gen}: " + " ".join(
                f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                for k, v in metrics.items()))
            rows.append({"protocol": protocol, "generator": gen, **metrics})

            if protocol == args.per_image_protocol:
                for p, s in zip(real_paths[rn], real_probs[rn]):
                    per_image_rows.append({
                        "generator": gen, "image_id": Path(p).stem, "label": 0, "score": s,
                    })
                for p, s in zip(fake_paths, fake_probs):
                    per_image_rows.append({
                        "generator": gen, "image_id": Path(p).stem, "label": 1, "score": s,
                    })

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
        "diffusion_ckpt": str(args.diffusion_ckpt),
        "variant": args.variant,
        "protocols": args.protocols,
        "per_image_protocol": args.per_image_protocol,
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

    fieldnames = ["protocol", "generator", "ACC", "AP", "R_ACC", "F_ACC", "N_real", "N_fake"]
    with args.results_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nResults written to {args.results_csv}")


if __name__ == "__main__":
    main()
