"""Evaluation and metric logging for the in-house detectors.

Produces the accuracies at the fixed 0.5 decision threshold reported in
"Full-image detection", "Cross-generator generalization" and "Inpainting
detection" (main paper).
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch
import wandb
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import PipelineConfig


def evaluate_model(model, test_loader, criterion, device):
    model.eval()

    running_loss = 0.0
    all_labels: list[float] = []
    all_preds: list[float] = []
    all_scores: list[float] = []

    for inputs, labels in tqdm(test_loader, desc="Ewaluacja", leave=False):
        inputs = inputs.to(device)
        labels = labels.to(device).float().unsqueeze(1)

        with torch.no_grad():
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            preds = (outputs > 0.5).float()

        running_loss += loss.item() * inputs.size(0)
        all_labels.extend(labels.squeeze(1).detach().cpu().numpy().tolist())
        all_preds.extend(preds.squeeze(1).detach().cpu().numpy().tolist())
        all_scores.extend(outputs.squeeze(1).detach().cpu().numpy().tolist())

    total_loss = running_loss / len(test_loader.dataset)

    total_acc = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)
    mcc = matthews_corrcoef(all_labels, all_preds)
    try:
        avg_precision = average_precision_score(all_labels, all_scores)
        auc_roc = roc_auc_score(all_labels, all_scores)
    except ValueError:
        avg_precision = 0.0
        auc_roc = 0.5

    metrics = {
        "test_loss": float(total_loss),
        "test_acc": float(total_acc),
        "test_auc": float(auc_roc),
        "precision": float(precision),
        "recall": float(recall),
        "average_precision": float(avg_precision),
        "mcc": float(mcc),
    }

    print(
        "Test "
        f"Loss: {metrics['test_loss']:.4f} "
        f"Acc: {metrics['test_acc']:.4f} "
        f"AUC: {metrics['test_auc']:.4f} "
        f"Precision: {metrics['precision']:.4f} "
        f"Recall: {metrics['recall']:.4f} "
        f"AP: {metrics['average_precision']:.4f} "
        f"MCC: {metrics['mcc']:.4f}"
    )
    return metrics


def cross_evaluate_experiments(experiments, wandb_runs_ids, device, config: PipelineConfig):
    for image_source_name, experiment in experiments.items():
        current_wandb_run = wandb.init(
            entity=config.wandb_entity,
            project=config.wandb_project,
            resume=True,
            id=wandb_runs_ids[image_source_name],
        )

        for test_source_name, test_source_experiment in experiments.items():
            if experiment.test_results is not None and experiment.test_results.get(test_source_name):
                print(
                    f"Test results for model {image_source_name} on data from {test_source_name} already recorded. "
                    "Skipping evaluation."
                )
                continue

            if experiment.test_results is None:
                experiment.test_results = {}

            print(f"\n--- Evaluating detection model {image_source_name} on data from: {test_source_name} ---")
            test_loader = DataLoader(
                test_source_experiment.datasets["test"],
                batch_size=config.batch_size,
                shuffle=False,
                num_workers=config.num_workers,
            )
            metrics = evaluate_model(experiment.model, test_loader, experiment.criterion, device)
            experiment.test_results[test_source_name] = metrics

            # Use summary instead of log to avoid clashes on 'step' when resuming a run
            current_wandb_run.summary.update(
                {
                    f"test_results/acc_vs_{test_source_name}": metrics["test_acc"],
                    f"test_results/auc_vs_{test_source_name}": metrics["test_auc"],
                    f"test_results/loss_vs_{test_source_name}": metrics["test_loss"],
                    f"test_results/precision_vs_{test_source_name}": metrics["precision"],
                    f"test_results/recall_vs_{test_source_name}": metrics["recall"],
                    f"test_results/average_precision_vs_{test_source_name}": metrics["average_precision"],
                    f"test_results/mcc_vs_{test_source_name}": metrics["mcc"],
                }
            )

        current_wandb_run.finish()


def plot_evaluation_matrix(experiments, random_animal, date_time, common_tags, output_dir: Path, wandb_project):
    image_source_names = list(experiments.keys())
    run = wandb.init(
        project=wandb_project,
        name=f"cross_evaluation_summary_{random_animal}_{date_time}",
        tags=["cross-evaluation"] + common_tags,
        job_type="report",
    )

    metric_keys = ["test_acc", "test_auc", "precision", "recall", "average_precision", "mcc"]
    metric_titles = {
        "test_acc": "Accuracy",
        "test_auc": "AUC-ROC",
        "precision": "Precision",
        "recall": "Recall",
        "average_precision": "Average Precision",
        "mcc": "MCC",
    }
    metric_dfs = {metric: pd.DataFrame(index=image_source_names, columns=image_source_names) for metric in metric_keys}

    for image_source_name, experiment in experiments.items():
        if experiment.test_results:
            for test_source, results in experiment.test_results.items():
                if not isinstance(results, dict):
                    continue
                for metric in metric_keys:
                    metric_dfs[metric].loc[image_source_name, test_source] = results.get(metric, 0.0)

    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: dict[str, str] = {}

    for metric in metric_keys:
        metric_df = metric_dfs[metric].astype(float)

        plt.figure(figsize=(10, 8))
        sns.set_theme(style="white")
        sns.heatmap(
            metric_df,
            annot=True,
            fmt=".4f",
            cmap="YlGnBu",
            cbar_kws={"label": metric_titles[metric]},
            linewidths=0.5,
        )

        metric_slug = metric.replace("_", "-")
        plot_path = output_dir / f"cross_model_evaluation_{metric_slug}_{date_time}.png"
        plt.title(f"Cross-Model Evaluation {metric_titles[metric]} Matrix", fontsize=16, pad=20)
        plt.xlabel("Test Data Source (Model's Test Set)", fontsize=12)
        plt.ylabel("Trained Model", fontsize=12)
        plt.tight_layout()
        plt.savefig(plot_path, dpi=300, bbox_inches="tight")
        plt.close()

        saved_paths[metric] = str(plot_path)

        df_to_log = metric_df.copy()
        df_to_log["Trained Model"] = df_to_log.index
        cols = df_to_log.columns.tolist()
        cols = [cols[-1]] + cols[:-1]
        df_to_log = df_to_log[cols]
        run.log({f"cross_eval_table_{metric}": wandb.Table(dataframe=df_to_log)})
        run.log({f"cross_eval_heatmap_{metric}": wandb.Image(str(plot_path))})

    run.finish()

    print("Saved evaluation matrix plots:")
    for metric, path in saved_paths.items():
        print(f"  - {metric}: {path}")

    return saved_paths
