from typing import Any

import torch.nn as nn


def extract_augmentation_config_detailed(transforms_compose):
    augmentation_config = {}

    for transform in transforms_compose.transforms:
        transform_name = transform.__class__.__name__
        params = {}

        for key, value in transform.__dict__.items():
            if key.startswith("_"):
                continue

            if isinstance(value, (int, float, bool, str)):
                params[key] = value
            elif isinstance(value, (list, tuple)):
                params[key] = list(value)
            elif isinstance(value, dict):
                params[key] = value

        if params:
            augmentation_config[transform_name] = params

    return augmentation_config


def extract_model_config(model):
    model_config: dict[str, Any] = {
        "backbone": {
            "architecture": model.__class__.__name__,
            "pretrained_weights": "IMAGENET1K_V1",
            "frozen": True,
        }
    }

    if hasattr(model, "fc") and model.fc is not None:
        head_layers = []
        total_params = 0
        trainable_params = 0

        if isinstance(model.fc, nn.Sequential):
            for i, layer in enumerate(model.fc):
                layer_info = {
                    "layer_index": i,
                    "type": layer.__class__.__name__,
                }

                if hasattr(layer, "in_features") and hasattr(layer, "out_features"):
                    in_features = getattr(layer, "in_features")
                    out_features = getattr(layer, "out_features")
                    layer_info["in_features"] = in_features
                    layer_info["out_features"] = out_features
                    layer_params = int(in_features) * int(out_features) + int(out_features)
                    layer_info["parameters"] = layer_params
                    total_params += layer_params
                    trainable_params += layer_params

                if hasattr(layer, "p"):
                    layer_info["dropout_p"] = layer.p

                head_layers.append(layer_info)

        model_config["head"] = {
            "type": "Sequential",
            "layers": head_layers,
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
        }

    total_model_params = sum(param.numel() for param in model.parameters())
    trainable_model_params = sum(param.numel() for param in model.parameters() if param.requires_grad)

    model_config["total_parameters"] = total_model_params
    model_config["trainable_parameters"] = trainable_model_params
    model_config["frozen_parameters"] = total_model_params - trainable_model_params

    return model_config


def setup_wandb_config(model, train_transforms, val_transforms, optimizer, config_values):
    model_config = extract_model_config(model)
    train_aug_config = extract_augmentation_config_detailed(train_transforms)
    val_aug_config = extract_augmentation_config_detailed(val_transforms)

    optimizer_config = {
        "type": optimizer.__class__.__name__,
        "lr": optimizer.param_groups[0]["lr"],
        "weight_decay": optimizer.param_groups[0].get("weight_decay", 0),
    }

    return {
        "model": model_config,
        "augmentation": {
            "train": train_aug_config,
            "val": val_aug_config,
        },
        "training": {
            "optimizer": optimizer_config,
            "batch_size": config_values.batch_size,
            "criterion": "BCELoss",
            "max_epochs": config_values.epochs,
        },
        "data": {
            "split_val_list": str(config_values.split_val_list),
            "split_test_list": str(config_values.split_test_list),
            "primary_real_source": config_values.primary_real_source_name,
            "random_seed": config_values.random_seed,
            "experiment_mode": config_values.experiment_mode,
            "semantic_scenario": config_values.semantic_scenario,
        },
    }
