"""ResNet50 and CLIP ViT-L/14 linear-probe detector heads.

The architectures reported in "Baseline evaluation" (main paper); layer sizes,
dropout and the frozen-backbone setup are described in "Training details" (supplementary material).
"""

import torch
import torch.nn as nn
from torchvision import models

from transformers import CLIPVisionModel
from .config import PipelineConfig
from .data import get_transforms
from .wandb_config import setup_wandb_config


class CLIPDetector(nn.Module):
    def __init__(self, model_name="openai/clip-vit-base-patch32"):
        super().__init__()
        self.clip = CLIPVisionModel.from_pretrained(model_name)
        for param in self.clip.parameters():
            param.requires_grad = False
            
        hidden_size = self.clip.config.hidden_size
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        outputs = self.clip(pixel_values=x)
        return self.fc(outputs.pooler_output)


def get_model(architecture="resnet50"):
    if architecture == "clip":
        return CLIPDetector()
        
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)

    for param in model.parameters():
        param.requires_grad = False

    model.fc = nn.Sequential(
        nn.Linear(2048, 256),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(256, 1),
        nn.Sigmoid(),
    )

    return model


def initialize_models_for_experiments(experiments, device: torch.device, config: PipelineConfig):
    wandb_runs_config = {}
    train_transforms = get_transforms(phase="train", architecture=config.architecture)
    val_transforms = get_transforms(phase="val", architecture=config.architecture)

    for image_source_name, experiment in experiments.items():
        model = get_model(architecture=config.architecture).to(device)
        experiment.model = model
        experiment.criterion = nn.BCELoss()
        
        # Optimizer only for the unfreezed parts (fc layer)
        target_params = model.fc.parameters()
        experiment.optimizer = torch.optim.Adam(target_params, lr=0.001)

        run_config = setup_wandb_config(
            model=model,
            train_transforms=train_transforms,
            val_transforms=val_transforms,
            optimizer=experiment.optimizer,
            config_values=config,
        )
        run_config["generator"] = image_source_name
        wandb_runs_config[image_source_name] = run_config

        print(f"✓ Prepared model, criterion, optimizer and W&B for experiment: {image_source_name}")

    return wandb_runs_config
