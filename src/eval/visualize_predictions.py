from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

from src.data.camvid_dataset import CamVidDataset
from src.models.deeplab_v3_plus import DeepLabV3Plus


def load_model(config, device):
    model_config = config["model"]
    checkpoint_path = config["checkpoints"]["DeepLabV3+"]

    if not Path(checkpoint_path).is_file():
        raise FileNotFoundError(checkpoint_path)

    model = DeepLabV3Plus(
        num_classes=model_config["num_classes"],
        n_freeze_layers=0,
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model


def denormalize_image(image):
    """Convert normalized (C, H, W) tensor to RGB uint8."""
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    image = image.cpu() * std + mean
    image = image.clamp(0, 1)  # C,H,W (0, 1)

    return (
        (image.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    )  # H,W,C (0, 255)


def decode_mask(mask, palette, ignore_index):
    """Convert a class-ID mask (H, W) to an RGB image."""
    mask = np.asarray(mask)
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)

    valid = (mask >= 0) & (mask < len(palette)) & (mask != ignore_index)

    rgb[valid] = palette[mask[valid]]

    return rgb


def main():
    with Path.open("configs/evaluation_config.yml", "r") as file:
        config = yaml.safe_load(file)

    output_dir = Path(config["output"]["results_dir"]) / "predictions_visualize"
    output_dir.mkdir(exist_ok=True, parents=True)

    dataset_config = config["dataset"]
    model_config = config["model"]
    ignore_index = dataset_config["ignore_index"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = CamVidDataset(
        root_dir=dataset_config["root_dir"],
        split="test",
        image_size=dataset_config["image_size"],
        ignore_index=ignore_index,
    )

    class_df = pd.read_csv(Path(dataset_config["root_dir"]) / "class_dict.csv")
    palette = class_df[["r", "g", "b"]].to_numpy(dtype=np.uint8)

    if len(palette) != model_config["num_classes"]:
        raise ValueError("The number of palette classes does not match num_classes.")

    model = load_model(config, device)

    # Select five evenly spaced samples from the test dataset.
    num_images = min(5, len(dataset))
    indices = np.linspace(0, len(dataset) - 1, num=num_images, dtype=int)

    column_titles = [
        "Image",
        "Ground Truth",
        "DeepLabV3+ Prediction",
        "Overlay",
    ]

    for index in indices:
        image, mask = dataset[int(index)]

        original = denormalize_image(image)
        ground_truth = mask.numpy()

        with torch.inference_mode():
            logits = model(image.unsqueeze(0).to(device))
            prediction = logits.argmax(dim=1)[0].cpu().numpy()

        ground_truth_rgb = decode_mask(ground_truth, palette, ignore_index)
        prediction_rgb = decode_mask(prediction, palette, ignore_index)

        overlay = (
            (
                0.5 * original.astype(np.float32)
                + 0.5 * prediction_rgb.astype(np.float32)
            )
            .clip(0, 255)
            .astype(np.uint8)
        )

        panels = [
            original,
            ground_truth_rgb,
            prediction_rgb,
            overlay,
        ]

        fig, axes = plt.subplots(1, 4, figsize=(20, 5))

        for ax, panel, title in zip(axes, panels, column_titles, strict=True):
            ax.imshow(panel)
            ax.set_title(title, fontsize=12)
            ax.axis("off")

        fig.suptitle(f"DeepLabV3+ On Test Sample {index}", fontsize=14)
        fig.tight_layout()

        save_path = output_dir / f"prediction_{index:03d}.png"
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

        print(f"Saved: {save_path}")

    print(f"All visualizations saved to: {output_dir}")


if __name__ == "__main__":
    main()
