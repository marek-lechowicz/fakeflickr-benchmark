"""Training loop for the ResNet50 / CLIP detectors.

Optimiser, scheduler, loss and epoch budget follow "Training details" (supplementary material);
the resulting numbers are reported in "Full-image detection" (main paper).
"""

import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import wandb
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import PipelineConfig


def train_model(
    image_source_name,
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    num_epochs,
    date_time,
    device,
    output_run_dir: Path,
    architecture: str,
    wandb_run=None,
):
    since = time.time()
    total_batches = 0

    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    best_auc = 0.0
    best_loss = float("inf")

    # Early stopping and scheduler
    patience = 3
    patience_counter = 0
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', patience=3, factor=0.5
    )

    history = {
        "train_loss": [], "train_acc": [], "train_auc": [], "train_precision": [], "train_recall": [],
        "val_loss": [], "val_acc": [], "val_auc": [], "val_precision": [], "val_recall": []
    }

    if wandb_run:
        wandb_run.define_metric("batch_loss", step_metric="batch_step")
        for phase in ["train", "val"]:
            wandb_run.define_metric(f"{phase}_loss", step_metric="epoch")
            wandb_run.define_metric(f"{phase}_acc", step_metric="epoch")
            wandb_run.define_metric(f"{phase}_auc", step_metric="epoch")
            wandb_run.define_metric(f"{phase}_precision", step_metric="epoch")
            wandb_run.define_metric(f"{phase}_recall", step_metric="epoch")

    for epoch in range(num_epochs):
        print(f"\nEpoka {epoch + 1}/{num_epochs}")
        print("-" * 10)

        for phase in ["train", "val"]:
            if phase == "train":
                model.train()
                dataloader = train_loader
            else:
                model.eval()
                dataloader = val_loader

            running_loss = 0.0
            running_corrects = torch.tensor(0.0, device=device)
            all_labels = []
            all_outputs = []

            for inputs, labels in tqdm(dataloader, desc=f"{phase.capitalize()} phase", leave=False):
                inputs = inputs.to(device)
                labels = labels.to(device).float().unsqueeze(1)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == "train"):
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                    preds = (outputs > 0.5).float()

                    if phase == "train":
                        loss.backward()
                        optimizer.step()
                        total_batches += 1
                        if wandb_run is not None:
                            wandb_run.log({"batch_loss": loss.item(), "batch_step": total_batches})

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data).float()
                
                # Collect for AUC
                all_labels.append(labels.detach().cpu().numpy())
                all_outputs.append(outputs.detach().cpu().numpy())

            epoch_loss = running_loss / len(dataloader.dataset)
            epoch_acc = (running_corrects.float() / len(dataloader.dataset)).item()
            
            # Metrics Calculation
            all_labels = np.vstack(all_labels)
            all_outputs = np.vstack(all_outputs)
            all_preds = (all_outputs > 0.5).astype(float)
            
            if wandb_run is not None:
                wandb_log_data = {
                    "epoch": epoch,
                    f"{phase}_loss": epoch_loss,
                    f"{phase}_acc": epoch_acc,
                    "lr": optimizer.param_groups[0]['lr']
                }

            if phase == "train":
                print(f"Train Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")
                history["train_loss"].append(epoch_loss)
                history["train_acc"].append(epoch_acc)
            else:
                epoch_auc = roc_auc_score(all_labels, all_outputs)
                epoch_precision = precision_score(all_labels, all_preds, zero_division=0)
                epoch_recall = recall_score(all_labels, all_preds, zero_division=0)

                if wandb_run is not None:
                    wandb_log_data.update({
                        f"{phase}_auc": epoch_auc,
                        f"{phase}_precision": epoch_precision,
                        f"{phase}_recall": epoch_recall,
                    })

                print(f"Val Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f} AUC: {epoch_auc:.4f} P: {epoch_precision:.4f} R: {epoch_recall:.4f}")

                history["val_loss"].append(epoch_loss)
                history["val_acc"].append(epoch_acc)
                history["val_auc"].append(epoch_auc)
                history["val_precision"].append(epoch_precision)
                history["val_recall"].append(epoch_recall)
                
                scheduler.step(epoch_auc)

                if epoch_auc > best_auc:
                    best_auc = epoch_auc
                    best_acc = epoch_acc
                    best_loss = epoch_loss
                    best_model_wts = copy.deepcopy(model.state_dict())
                    patience_counter = 0
                    
                    local_model_path = f"{architecture}_detector_{image_source_name}_{date_time}.pth"
                    torch.save(model.state_dict(), local_model_path)
                    print(f"--> Saved new best model (AUC: {best_auc:.4f})")

                    if wandb_run is not None:
                        wandb_log_data.update({
                            "best_model_epoch": epoch,
                            "best_val_auc": best_auc,
                            "best_val_acc": best_acc,
                            "best_val_loss": best_loss,
                        })
                        artifact = wandb.Artifact(
                            f"{architecture}-detector-{image_source_name}-{date_time}", type="model"
                        )
                        artifact.add_file(local_model_path)
                        wandb_run.log_artifact(artifact)
                else:
                    patience_counter += 1
            
            if wandb_run is not None:
                wandb_run.log(wandb_log_data)

        if patience_counter >= patience:
            print(f"\nEarly stopping po {epoch + 1} epokach.")
            break

    time_elapsed = time.time() - since
    print(f"\nTraining finished in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s")
    print(f"Najlepsze Val Acc: {best_acc:.4f}")

    output_run_dir.mkdir(parents=True, exist_ok=True)
    final_path = output_run_dir / f"{architecture}_detector_{image_source_name}_{date_time}.pth"

    local_tmp_model = Path(f"{architecture}_detector_{image_source_name}_{date_time}.pth")
    if local_tmp_model.exists():
        local_tmp_model.replace(final_path)

    model.load_state_dict(best_model_wts)

    history_path = output_run_dir / f"{architecture}_detector_training_history_{image_source_name}_{date_time}.json"
    with history_path.open("w", encoding="utf-8") as handle:
        json.dump(history, handle)

    return model, history


def train_all_experiments(experiments, wandb_runs_config, random_animal: str, date_time: str, config: PipelineConfig, device):
    wandb_runs_ids = {}
    common_tags = [config.architecture, "detection", "extended-experiment", random_animal, date_time]
    if config.experiment_mode == "semantic":
        common_tags.extend(["semantics", config.semantic_scenario])
    training_session_name = f"{config.architecture}_{random_animal}_{date_time}"
    output_run_dir = config.active_results_base_dir / f"{config.architecture}_{date_time}"

    print(f"Training session tag: {training_session_name}")

    for image_source_name, experiment in experiments.items():
        print(f"\n--- Training detector model on images from generator: {image_source_name} ---")

        current_wandb_run = wandb.init(
            entity=config.wandb_entity,
            project=config.wandb_project,
            name=f"{training_session_name}_{image_source_name}",
            tags=[image_source_name] + common_tags,
            config=wandb_runs_config[image_source_name],
        )
        wandb_runs_ids[image_source_name] = current_wandb_run.id

        train_loader = DataLoader(
            experiment.datasets["train"],
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=config.num_workers,
        )
        val_loader = DataLoader(
            experiment.datasets["val"],
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
        )

        trained_model, history = train_model(
            image_source_name=image_source_name,
            model=experiment.model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=experiment.criterion,
            optimizer=experiment.optimizer,
            num_epochs=config.epochs,
            date_time=date_time,
            device=device,
            output_run_dir=output_run_dir,
            architecture=config.architecture,
            wandb_run=current_wandb_run,
        )

        experiment.model = trained_model
        experiment.history = history
        current_wandb_run.finish()
        print(f"Finished training for generator: {image_source_name}")

    return wandb_runs_ids, common_tags
