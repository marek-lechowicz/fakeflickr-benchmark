"""Experiment matrix driver: trains one detector per generator and evaluates it on all.

Generates the cross-generator accuracy matrices of "Cross-generator
generalization" (main paper, Table 4), and the background-matched runs of
"Recursive generative inpainting detection" (main paper, Table 6).
"""

from dataclasses import dataclass, field

import torch
import torch.nn as nn


@dataclass
class GeneratorExperiment:
    generator_name: str
    model: nn.Module | None = None
    criterion: nn.Module | None = None
    optimizer: torch.optim.Optimizer | None = None
    datasets: dict = field(default_factory=dict)
    history: dict = field(default_factory=dict)
    test_results: dict = field(default_factory=dict)
