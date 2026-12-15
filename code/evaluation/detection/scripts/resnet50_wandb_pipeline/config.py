"""Paths and pipeline configuration for the ResNet50 / CLIP detector experiments.

Backs "Baseline evaluation / Full-image detection" and "Cross-generator
generalization" (main paper).
"""

from dataclasses import dataclass, field
from pathlib import Path


def _detection_root() -> Path:
    return Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class PipelineConfig:
    real_sources: dict[str, Path] = field(
        default_factory=lambda: {
            "real": Path("/absolute/path/to/FakeFlickr/data/fake-flickr/real"),
            "real_rescaled": Path("/absolute/path/to/FakeFlickr/data/fake-flickr/real_rescaled"),
            "flux_1_dev": Path("/absolute/path/to/FakeFlickr/data/fake-flickr/generated/flux_1_dev/img"),
            "sd_3_5_large": Path("/absolute/path/to/FakeFlickr/data/fake-flickr/generated/sd_3_5_large/img"),
        }
    )
    fake_sources: dict[str, Path] = field(
        default_factory=lambda: {
            "flux_1_dev": Path("/absolute/path/to/FakeFlickr/data/fake-flickr/generated/flux_1_dev/img"),
            "sd_1_5": Path("/absolute/path/to/FakeFlickr/data/fake-flickr/generated/sd_1_5/img"),
            "sd_3_5_large": Path("/absolute/path/to/FakeFlickr/data/fake-flickr/generated/sd_3_5_large/img"),
            "sdxl_turbo": Path("/absolute/path/to/FakeFlickr/data/fake-flickr/generated/sdxl_turbo/img"),
            "z_image_turbo": Path("/absolute/path/to/FakeFlickr/data/fake-flickr/generated/z_image_turbo/img"),
            "flux_fill_real_rescaled": Path("/absolute/path/to/FakeFlickr/data/fake-flickr/generated/flux_fill_real_rescaled/img"),
            "flux_fill_flux_1_dev": Path("/absolute/path/to/FakeFlickr/data/fake-flickr/generated/flux_fill_flux_1_dev/img"),
            "flux_fill_sd_3_5_large": Path("/absolute/path/to/FakeFlickr/data/fake-flickr/generated/flux_fill_sd_3_5_large/img"),
        }
    )
    split_val_list: Path = Path("/absolute/path/to/FakeFlickr/data/flickr30k_entities/val.txt")
    split_test_list: Path = Path("/absolute/path/to/FakeFlickr/data/flickr30k_entities/test.txt")
    primary_real_source_name: str = "real"
    results_base_dir: Path = field(default_factory=lambda: _detection_root() / "results")
    experiment_mode: str = "standard"
    semantic_scenario: str = "mirror"
    random_seed: int = 180
    deterministic_debug: bool = False  # Set to True to force deterministic CuDNN algorithms (may slow down training)
    epochs: int = 20
    batch_size: int = 32
    debug: bool = False
    debug_limit: int = 1000
    num_workers: int = 4
    wandb_entity: str = "your-wandb-entity"
    wandb_project: str = "fake-flickr"
    architecture: str = "clip"

    @property
    def standard_results_dir(self) -> Path:
        return self.results_base_dir / "standard"

    @property
    def semantic_results_dir(self) -> Path:
        return self.results_base_dir / "semantic"

    @property
    def active_results_base_dir(self) -> Path:
        if self.experiment_mode == "semantic":
            return self.semantic_results_dir
        return self.standard_results_dir

    @property
    def semantic_ids_dir(self) -> Path:
        return self.semantic_results_dir
