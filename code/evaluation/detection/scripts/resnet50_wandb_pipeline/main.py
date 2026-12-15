"""Entry point for the in-house detector experiments.

Runs the configurations reported in "Baseline evaluation" (main paper).
"""

import time
import shutil
from pathlib import Path

import random
import numpy as np
import torch

from .config import PipelineConfig
from .data import choose_random_animal, prepare_experiments
from .evaluation import cross_evaluate_experiments, plot_evaluation_matrix
from .modeling import initialize_models_for_experiments
from .training import train_all_experiments


def set_seed(config: PipelineConfig) -> None:
    seed = config.random_seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if config.deterministic_debug:
        # Forcing deterministic algorithms for reproducibility (might impact performance)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        print("!!! DETERMINISTIC DEBUG MODE ENABLED !!!")


def _ensure_results_layout(config: PipelineConfig) -> None:
    config.standard_results_dir.mkdir(parents=True, exist_ok=True)
    config.semantic_results_dir.mkdir(parents=True, exist_ok=True)

    for path in config.results_base_dir.glob(f"{config.architecture}_*"):
        if not path.is_dir():
            continue
        target = config.standard_results_dir / path.name
        if target.exists():
            continue
        shutil.move(str(path), str(target))


def run_pipeline(config: PipelineConfig | None = None):
    if config is None:
        config = PipelineConfig()
    set_seed(config)
    _ensure_results_layout(config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    experiments = prepare_experiments(config)
    wandb_runs_config = initialize_models_for_experiments(experiments, device=device, config=config)

    base_dir = Path(__file__).resolve().parent.parent.parent
    random_animal = choose_random_animal(base_dir=base_dir)
    date_time = time.strftime("%Y%m%d-%H%M%S")

    wandb_runs_ids, common_tags = train_all_experiments(
        experiments=experiments,
        wandb_runs_config=wandb_runs_config,
        random_animal=random_animal,
        date_time=date_time,
        config=config,
        device=device,
    )

    cross_evaluate_experiments(
        experiments=experiments,
        wandb_runs_ids=wandb_runs_ids,
        device=device,
        config=config,
    )

    output_plot_dir = config.active_results_base_dir / f"{config.architecture}_{date_time}" / "plots"
    plot_evaluation_matrix(
        experiments=experiments,
        random_animal=random_animal,
        date_time=date_time,
        common_tags=common_tags,
        output_dir=output_plot_dir,
        wandb_project=config.wandb_project,
    )


if __name__ == "__main__":
    run_pipeline()
