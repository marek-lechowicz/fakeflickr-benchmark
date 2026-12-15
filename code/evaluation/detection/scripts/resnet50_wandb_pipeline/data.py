"""Dataset and augmentation pipeline for the in-house detectors.

Implements the paired real/fake sampling and the augmentation stack documented in
"Training details" (supplementary material); splits follow the Flickr30k Entities train/val/test
identifiers as described in "Dataset construction" (main paper).
"""

import csv
import random
from pathlib import Path

import albumentations as A
import cv2
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset

from .config import PipelineConfig
from .experiment import GeneratorExperiment

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}


def get_transforms(phase: str = "train", architecture: str = "resnet50") -> A.Compose:
    if architecture == "clip":
        mean = [0.48145466, 0.4578275, 0.40821073]
        std = [0.26862954, 0.26130258, 0.27577711]
    else:
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]

    if phase == "train":
        return A.Compose(
            [
                A.SmallestMaxSize(max_size=256),
                A.RandomCrop(height=224, width=224),
                A.ImageCompression(quality_range=(70, 95), p=0.1),  # type: ignore
                A.HorizontalFlip(p=0.5),
                A.RandomBrightnessContrast(p=0.2),
                A.GaussNoise(p=0.2),
                A.Normalize(mean=mean, std=std),
                ToTensorV2(),
            ]
        )

    # For the val/test phase
    return A.Compose(
        [
            A.SmallestMaxSize(max_size=256),
            A.CenterCrop(height=224, width=224),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ]
    )


class AIDetectionDataset(Dataset):
    def __init__(self, file_paths, labels, transform=None):
        self.file_paths = file_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        path = self.file_paths[idx]
        label = self.labels[idx]

        image = cv2.imread(path)
        if image is None:
            raise ValueError(
                f"Failed to load image at path: {path}. File may be missing, corrupted, or unreadable."
            )

        # Equalize format bias by compressing lossless images (PNG/WebP) to jpg with quality 90
        # This prevents the model from learning to distinguish file formats instead of AI artifacts
        if not str(path).lower().endswith((".jpg", ".jpeg")):
            success, encoded_image = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            if success:
                image = cv2.imdecode(encoded_image, cv2.IMREAD_COLOR)

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.transform:
            augmented = self.transform(image=image)
            image = augmented["image"]

        return image, torch.tensor(label, dtype=torch.float32)


def read_split_ids(file_path: Path) -> set[str]:
    if not file_path.exists():
        raise FileNotFoundError(f"Split file does not exist: {file_path}")

    return {
        line.strip().replace("\r", "")
        for line in file_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def index_source_images_by_id(source_dir: Path, source_name: str) -> dict[str, str]:
    if not source_dir.exists() or not source_dir.is_dir():
        raise FileNotFoundError(f"Source directory for '{source_name}' not found: {source_dir}")

    indexed_files: dict[str, str] = {}
    for file_path in source_dir.iterdir():
        if not file_path.is_file():
            continue
        if file_path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            continue

        image_id = file_path.stem
        if image_id in indexed_files:
            raise ValueError(
                f"Duplicate image id '{image_id}' in source '{source_name}' (dir: {source_dir})."
            )
        indexed_files[image_id] = str(file_path)

    if not indexed_files:
        raise ValueError(f"No supported image files found in source '{source_name}' ({source_dir}).")

    return indexed_files


def build_experiment_specs(config: PipelineConfig) -> list[dict[str, str]]:
    specs: list[dict[str, str]] = []

    for fake_source_name in config.fake_sources.keys():
        specs.append(
            {
                "experiment_name": f"{fake_source_name}__vs__{config.primary_real_source_name}",
                "real_source_name": config.primary_real_source_name,
                "fake_source_name": fake_source_name,
            }
        )


    specs.append(
        {
            "experiment_name": "flux_fill_real_rescaled__vs__real_rescaled",
            "real_source_name": "real_rescaled",
            "fake_source_name": "flux_fill_real_rescaled",
        }
    )
    specs.append(
        {
            "experiment_name": "flux_fill_flux_1_dev__vs__flux_1_dev",
            "real_source_name": "flux_1_dev",
            "fake_source_name": "flux_fill_flux_1_dev",
        }
    )
    specs.append(
        {
            "experiment_name": "flux_fill_sd_3_5_large__vs__sd_3_5_large",
            "real_source_name": "sd_3_5_large",
            "fake_source_name": "flux_fill_sd_3_5_large",
        }
    )

    if len(specs) != 11:
        raise ValueError(f"Expected exactly 11 experiment specs, got {len(specs)}.")

    return specs


def resolve_paths_for_ids(
    indexed_source: dict[str, str],
    ids: set[str],
    source_name: str,
    split_name: str,
) -> list[str]:
    missing_ids = sorted(ids - set(indexed_source.keys()))
    if missing_ids:
        preview = ", ".join(missing_ids[:10])
        raise ValueError(
            f"Source '{source_name}' is missing {len(missing_ids)} ids for split '{split_name}'. "
            f"Examples: {preview}"
        )

    return [indexed_source[image_id] for image_id in sorted(ids)]


def _select_semantic_ids(train_ids: set[str], random_seed: int) -> tuple[set[str], set[str], set[str]]:
    ordered_ids = sorted(train_ids)
    rng = random.Random(random_seed)
    rng.shuffle(ordered_ids)

    mirror_count = len(ordered_ids) // 2
    mirror_ids = set(ordered_ids[:mirror_count])

    half_index = len(ordered_ids) // 2
    distinct_real_ids = ordered_ids[:half_index]
    distinct_fake_ids = ordered_ids[half_index:]
    distinct_count = min(len(distinct_real_ids), len(distinct_fake_ids))

    return (
        mirror_ids,
        set(distinct_real_ids[:distinct_count]),
        set(distinct_fake_ids[:distinct_count]),
    )


def _write_semantic_ids_csvs(
    output_dir: Path,
    mirror_ids: set[str],
    distinct_real_ids: set[str],
    distinct_fake_ids: set[str],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    mirror_path = output_dir / "semantic_mirror_ids.csv"
    with mirror_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_id"])
        for image_id in sorted(mirror_ids):
            writer.writerow([image_id])

    distinct_path = output_dir / "semantic_distinct_ids.csv"
    real_ids_sorted = sorted(distinct_real_ids)
    fake_ids_sorted = sorted(distinct_fake_ids)
    with distinct_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["real_image_id", "fake_image_id"])
        for real_id, fake_id in zip(real_ids_sorted, fake_ids_sorted):
            writer.writerow([real_id, fake_id])

    print(f"Saved semantic ID CSVs:\n  - {mirror_path}\n  - {distinct_path}")


def choose_random_animal(base_dir: Path) -> str:
    animals_file = base_dir / "animals.txt"
    animals_used_file = base_dir / "animals_used.txt"

    if not animals_file.exists():
        animals = [
            "panda", "koala", "tiger", "lion", "elephant", "giraffe", "zebra",
            "penguin", "dolphin", "whale", "eagle", "falcon", "owl", "parrot",
            "fox", "wolf", "bear", "rabbit", "squirrel", "otter", "seal",
            "leopard", "cheetah", "jaguar", "lynx", "cougar", "panther",
            "kangaroo", "platypus", "hedgehog", "raccoon", "badger", "beaver",
            "hawk", "swan", "peacock", "flamingo", "toucan", "pelican",
            "shark", "octopus", "turtle", "gecko", "chameleon", "iguana",
        ]
        animals_file.write_text("\n".join(animals), encoding="utf-8")

    animals = [line.strip() for line in animals_file.read_text(encoding="utf-8").splitlines() if line.strip()]

    if not animals:
        print("WARNING: No animals left in file! Restoring from used animals...")
        if not animals_used_file.exists():
            raise ValueError("No animals available and no used animals file found!")
        animals = [
            line.strip()
            for line in animals_used_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        animals_file.write_text("\n".join(animals), encoding="utf-8")
        animals_used_file.write_text("", encoding="utf-8")

    random_animal = random.choice(animals)
    animals.remove(random_animal)

    animals_file.write_text("\n".join(animals), encoding="utf-8")
    with animals_used_file.open("a", encoding="utf-8") as handle:
        handle.write(random_animal + "\n")

    print(f"Animals remaining: {len(animals)}")
    return random_animal


def prepare_experiments(config: PipelineConfig) -> dict[str, GeneratorExperiment]:
    experiments: dict[str, GeneratorExperiment] = {}
    all_source_paths = {**config.real_sources, **config.fake_sources}
    source_indices = {
        source_name: index_source_images_by_id(source_path, source_name)
        for source_name, source_path in all_source_paths.items()
    }

    base_real_source = source_indices[config.primary_real_source_name]
    base_real_ids = set(base_real_source.keys())

    val_ids = read_split_ids(config.split_val_list)
    test_ids = read_split_ids(config.split_test_list)

    overlap = val_ids.intersection(test_ids)
    if overlap:
        raise ValueError(f"val and test splits overlap for {len(overlap)} ids.")

    missing_val = sorted(val_ids - base_real_ids)
    missing_test = sorted(test_ids - base_real_ids)
    if missing_val:
        raise ValueError(
            f"{len(missing_val)} val ids are missing in '{config.primary_real_source_name}'."
        )
    if missing_test:
        raise ValueError(
            f"{len(missing_test)} test ids are missing in '{config.primary_real_source_name}'."
        )

    train_ids = base_real_ids - val_ids - test_ids
    if not train_ids:
        raise ValueError("Train split is empty after removing val/test ids.")

    print(f"Global split from {config.primary_real_source_name} -> Train: {len(train_ids)}, Val: {len(val_ids)}, Test: {len(test_ids)}")

    selected_train_real_ids = train_ids
    selected_train_fake_ids = train_ids

    if config.experiment_mode == "semantic":
        if config.semantic_scenario not in {"mirror", "distinct"}:
            raise ValueError(
                f"Invalid semantic scenario '{config.semantic_scenario}'. Use 'mirror' or 'distinct'."
            )

        mirror_ids, distinct_real_ids, distinct_fake_ids = _select_semantic_ids(
            train_ids=train_ids,
            random_seed=config.random_seed,
        )
        _write_semantic_ids_csvs(
            output_dir=config.semantic_ids_dir,
            mirror_ids=mirror_ids,
            distinct_real_ids=distinct_real_ids,
            distinct_fake_ids=distinct_fake_ids,
        )

        if config.semantic_scenario == "mirror":
            selected_train_real_ids = mirror_ids
            selected_train_fake_ids = mirror_ids
        else:
            selected_train_real_ids = distinct_real_ids
            selected_train_fake_ids = distinct_fake_ids

        print(
            "Semantic training split selected -> "
            f"scenario: {config.semantic_scenario}, "
            f"real train ids: {len(selected_train_real_ids)}, "
            f"fake train ids: {len(selected_train_fake_ids)}"
        )

    experiment_specs = build_experiment_specs(config)
    print(f"Prepared {len(experiment_specs)} experiments.")

    for spec in experiment_specs:
        experiment_name = spec["experiment_name"]
        real_source_name = spec["real_source_name"]
        fake_source_name = spec["fake_source_name"]

        real_source = source_indices[real_source_name]
        fake_source = source_indices[fake_source_name]

        real_train = resolve_paths_for_ids(
            real_source,
            selected_train_real_ids,
            real_source_name,
            "train",
        )
        real_val = resolve_paths_for_ids(real_source, val_ids, real_source_name, "val")
        real_test = resolve_paths_for_ids(real_source, test_ids, real_source_name, "test")

        fake_train = resolve_paths_for_ids(
            fake_source,
            selected_train_fake_ids,
            fake_source_name,
            "train",
        )
        fake_val = resolve_paths_for_ids(fake_source, val_ids, fake_source_name, "val")
        fake_test = resolve_paths_for_ids(fake_source, test_ids, fake_source_name, "test")

        train_files = real_train + fake_train
        train_labels = [0] * len(real_train) + [1] * len(fake_train)
        val_files = real_val + fake_val
        val_labels = [0] * len(real_val) + [1] * len(fake_val)
        test_files = real_test + fake_test
        test_labels = [0] * len(real_test) + [1] * len(fake_test)

        if config.debug:
            combined_train = list(zip(train_files, train_labels))
            combined_val = list(zip(val_files, val_labels))
            combined_test = list(zip(test_files, test_labels))

            random.seed(config.random_seed)
            random.shuffle(combined_train)
            random.shuffle(combined_val)
            random.shuffle(combined_test)

            train_files, train_labels = zip(*combined_train)
            val_files, val_labels = zip(*combined_val)
            test_files, test_labels = zip(*combined_test)

            train_files = train_files[: config.debug_limit]
            train_labels = train_labels[: config.debug_limit]
            val_files = val_files[: config.debug_limit]
            val_labels = val_labels[: config.debug_limit]
            test_files = test_files[: config.debug_limit]
            test_labels = test_labels[: config.debug_limit]
            print("  [DEBUG MODE] Limited datasets.")

        print(f"Experiment: {experiment_name}")
        print(f"  Real source: {real_source_name}")
        print(f"  Fake source: {fake_source_name}")
        print(f"  Train set: {len(train_files)} files")
        print(f"  Val set:   {len(val_files)} files")
        print(f"  Test set:  {len(test_files)} files")

        train_dataset = AIDetectionDataset(train_files, train_labels, transform=get_transforms("train", config.architecture))
        val_dataset = AIDetectionDataset(val_files, val_labels, transform=get_transforms("val", config.architecture))
        test_dataset = AIDetectionDataset(test_files, test_labels, transform=get_transforms("test", config.architecture))

        experiments[experiment_name] = GeneratorExperiment(generator_name=experiment_name)
        experiments[experiment_name].datasets = {
            "train": train_dataset,
            "val": val_dataset,
            "test": test_dataset,
        }

    return experiments
