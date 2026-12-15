import argparse
from dataclasses import replace

from resnet50_wandb_pipeline.config import PipelineConfig
from resnet50_wandb_pipeline.main import run_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ResNet50 W&B pipeline")
    parser.add_argument(
        "--mode",
        choices=["standard", "semantic"],
        default="standard",
        help="Experiment mode: standard (current behavior) or semantic (half-size scenarios).",
    )
    parser.add_argument(
        "--scenario",
        choices=["mirror", "distinct"],
        default="mirror",
        help="Semantic scenario to run when mode is semantic.",
    )
    parser.add_argument(
        "--architecture",
        choices=["resnet50", "clip"],
        default="clip",
        help="Architecture to use: resnet50 or clip.",
    )
    parser.add_argument(
        "--deterministic-debug",
        default=False,
        action="store_true",
        help="Enable deterministic mode for CuDNN (slower training, but fully reproducible).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    config = replace(
        PipelineConfig(),
        experiment_mode=args.mode,
        semantic_scenario=args.scenario,
        architecture=args.architecture,
        deterministic_debug=args.deterministic_debug,
    )
    run_pipeline(config=config)
