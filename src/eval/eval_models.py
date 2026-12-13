import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from src.data.camvid_dataset import CamVidDataset
from src.models.deeplab_v3_plus import DeepLabV3Plus
from src.models.naive_segmentation import NaiveSegmentationModel
from src.models.u_net import UNetSegmentationModel
from src.utils.logger import setup_logger
from src.utils.train_utils import run_epoch


def visualize_evaluation_results(df, output_dir):

    metrics = [
        ("Test Loss", "Test Loss"),
        ("Pixel Accuracy", "Pixel Accuracy"),
        ("mIoU", "Mean IoU"),
    ]

    for metric, title in metrics:
        fig, ax = plt.subplots(figsize=(8, 5))

        bars = ax.bar(df["Model"], df[metric], width=0.6)

        ax.set_title(title)
        ax.set_ylabel(metric)
        ax.set_xlabel("Model")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.set_axisbelow(True)

        # Display each value above its bar
        ax.bar_label(bars, fmt="%.3f", padding=4)

        # Leave room above the bars for labels
        ax.margins(y=0.15)

        fig.tight_layout()

        output_path = output_dir / f"{metric.lower().replace(' ', '_')}.png"
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)


def load_checkpoint(model, checkpoint_path, device):
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model


def build_models(num_classes, n_freeze_layers=0):
    """Instantiate architectures with their original training settings."""
    return {
        "Naive": NaiveSegmentationModel(num_classes, n_freeze_layers),
        "U-Net": UNetSegmentationModel(num_classes, n_freeze_layers),
        "DeepLabV3+": DeepLabV3Plus(num_classes, n_freeze_layers),
    }


def calculate_per_class_metrics(confusion_matrix: torch.Tensor):
    """Calculate per-class pixel accuracy (recall) and IoU."""
    cm = confusion_matrix.to(dtype=torch.float32)

    true_positive = cm.diag()
    ground_truth_count = cm.sum(dim=1)
    predicted_count = cm.sum(dim=0)

    # Per-class pixel accuracy: fraction of true class pixels correctly predicted
    per_class_acc = torch.full_like(ground_truth_count, float("nan"))
    valid_acc = ground_truth_count > 0
    per_class_acc[valid_acc] = true_positive[valid_acc] / ground_truth_count[valid_acc]

    # Per-class IoU
    union = ground_truth_count + predicted_count - true_positive
    iou = torch.full_like(union, float("nan"))
    valid_iou = union > 0
    iou[valid_iou] = true_positive[valid_iou] / union[valid_iou]

    return per_class_acc, iou


def load_class_names(class_dict_path, num_classes):
    """Read class names in the same order as the CamVid label IDs."""
    class_dict = pd.read_csv(class_dict_path)

    name_column = "name"

    class_names = class_dict[name_column].astype(str).tolist()

    if len(class_names) != num_classes:
        error_msg = (
            f"Number of class names ({len(class_names)}) does not match "
            f"the number of classes ({num_classes})."
        )
        raise ValueError(error_msg)

    return class_names


def main():
    with Path.open("configs/evaluation_config.yml", "r") as file:
        config = yaml.safe_load(file)

    output_config = config["output"]
    log_dir = Path(output_config["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)

    setup_logger(f"{log_dir}/{output_config['log_name']}")
    logger = logging.getLogger(__name__)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Evaluation device: %s", device)

    dataset_config = config["dataset"]
    eval_config = config["evaluation"]
    model_config = config["model"]

    num_classes = model_config["num_classes"]
    ignore_index = dataset_config["ignore_index"]

    class_names = load_class_names(
        Path(f"{dataset_config['root_dir']}/class_dict.csv"),
        num_classes,
    )

    test_dataset = CamVidDataset(
        root_dir=dataset_config["root_dir"],
        split="test",
        image_size=dataset_config["image_size"],
        ignore_index=ignore_index,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=eval_config["batch_size"],
        shuffle=False,
        num_workers=eval_config["num_workers"],
        pin_memory=(device.type == "cuda"),
    )

    models = build_models(
        num_classes,
    )

    criterion = nn.CrossEntropyLoss(ignore_index=ignore_index)
    checkpoint_config = config["checkpoints"]

    overall_results = []
    per_class_results = {
        "Class": class_names,
    }

    for model_name, model in models.items():
        checkpoint_path = checkpoint_config[model_name]

        if not Path(checkpoint_path).is_file():
            raise FileNotFoundError(checkpoint_path)

        logger.info("Evaluating %s", model_name)

        trained_model = load_checkpoint(
            model,
            checkpoint_path,
            device,
        )

        metrics = run_epoch(
            model=trained_model,
            n_freeze_layers=0,
            loader=test_loader,
            criterion=criterion,
            device=device,
            num_classes=num_classes,
            ignore_index=ignore_index,
            optimizer=None,
            logger=None,
        )

        overall_results.append(
            {
                "Model": model_name,
                "Test Loss": metrics["loss"],
                "Pixel Accuracy": metrics["pixel_accuracy"],
                "mIoU": metrics["miou"],
            }
        )

        class_accuracies, class_ious = calculate_per_class_metrics(
            metrics["confusion_matrix"]
        )

        per_class_results[f"{model_name} Pixel Accuracy"] = (
            class_accuracies.cpu().numpy()
        )
        per_class_results[f"{model_name} IoU"] = class_ious.cpu().numpy()

        logger.info(
            "%s | Loss: %.4f | Pixel Accuracy: %.4f | mIoU: %.4f",
            model_name,
            metrics["loss"],
            metrics["pixel_accuracy"],
            metrics["miou"],
        )

    output_results_dir = Path(output_config["results_dir"]) / "model_comparison"
    output_results_dir.mkdir(parents=True, exist_ok=True)

    overall_df = pd.DataFrame(overall_results)
    overall_path = output_results_dir / "model_comparison.csv"
    overall_df.to_csv(overall_path, index=False)
    visualize_evaluation_results(overall_df, output_results_dir)
    per_class_df = pd.DataFrame(per_class_results)
    per_class_path = output_results_dir / "per_class_iou.csv"
    per_class_df.to_csv(per_class_path, index=False)

    logger.info("Saved results to %s", output_results_dir)


if __name__ == "__main__":
    main()
