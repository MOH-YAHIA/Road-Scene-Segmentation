<h1 align="center">Road Scene Semantic Segmentation</h1>

This project explores how different deep learning architectures perform on road-scene semantic segmentation. It establishes a **baseline model**, investigates the benefits of skip connections through **U-Net**, and evaluates **DeepLabV3+** with atrous convolutions and multi-scale context extraction.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Model Architectures](#model-architectures)
  - [Naive Encoder–Decoder](#1-naive-encoderdecoder-baseline)
  - [U-Net](#2-u-net)
  - [DeepLabV3+](#3-deeplabv3)
- [Training Methodology](#training-methodology)
- [Evaluation Results](#evaluation-results)
- [Qualitative Predictions](#qualitative-predictions)
- [Project Structure](#project-structure)
- [References](#references)

---

## Project Overview

The main objectives of this project are:

- Implement a simple encoder–decoder model to establish a baseline.
- Investigate how U-Net skip connections improve spatial information recovery.
- Explore DeepLabV3+ and its ability to capture multi-scale contextual information.
- Compare the models under a consistent evaluation setup.

### Models at a glance

| Model | Main idea | Purpose |
|---|---|---|
| Naive Encoder–Decoder | Encoder followed by a decoder | Establish a baseline |
| U-Net | Encoder–decoder with skip connections | Recover fine-grained spatial details |
| DeepLabV3+ | Atrous convolutions, ASPP, and decoder | Capture multi-scale context and refine boundaries |

---

## Dataset

This project uses the **CamVid (Cambridge-driving Labeled Video Database)** dataset, a road-scene dataset containing driving images and pixel-level semantic annotations.

**Dataset source:** [CamVid on Kaggle](https://www.kaggle.com/datasets/carlolepelaars/camvid)

CamVid provides real-world urban driving scenes with different road layouts, buildings, vehicles, pedestrians, and other objects. Each labeled image has a corresponding segmentation mask.

### Data preprocessing

The preprocessing pipeline includes:

- Applying the appropriate normalization for the pretrained ResNet backbone.
- Converting segmentation masks into class-index tensors suitable for multi-class pixel classification.
- Using an ignore index of `-1` for pixels excluded from the loss and evaluation, where applicable.

### Data Augmentation

Training-time data augmentation is applied to improve model robustness to variations in road-scene images. Validation and test images are processed without random training augmentations.

- **Random Crop:** Randomly crops training images and applies the exact same spatial crop to their corresponding segmentation masks, preserving pixel-level alignment.
- **ColorJitter:** Applies random brightness (`0.3`), contrast (`0.3`), and saturation (`0.2`) adjustments to improve robustness to varying lighting conditions and color variations.
- **Gaussian Blur:** Applies Gaussian blur with `kernel_size=(3, 3)` and `sigma=(0.1, 2.0)` to simulate varying levels of image blur and improve robustness to motion-related blur.

---
## Model Architectures

This project compares three semantic segmentation architectures: a Naive Encoder–Decoder baseline, U-Net, and DeepLabV3+.

### 1. Naive Encoder–Decoder (Baseline)

The Naive Encoder–Decoder serves as the baseline for evaluating the performance improvements offered by more advanced architectures. It follows the fundamental encoder–decoder design commonly used in dense prediction tasks.

**Encoder**

The encoder extracts increasingly abstract visual features while progressively reducing spatial resolution. Deeper feature maps contain richer semantic information but less precise spatial detail.

This project uses a ResNet-50-based encoder to extract hierarchical visual features.

**Decoder**

The decoder progressively upsamples the encoded representation to recover spatial resolution and generate dense feature maps. A final prediction layer maps these features to the segmentation classes.

For each pixel, the predicted class is the one with the highest logit value.

**Limitations**

Downsampling can discard fine-grained spatial information, making it challenging to recover precise object boundaries and small structures. Without explicit skip connections or a dedicated multi-scale context module, the decoder must reconstruct spatial details primarily from the encoded representation.


### 2. U-Net

**Architecture diagram**

<img src="images/u_net_arch.png" alt="U-Net Architecture" width="800" />

U-Net is an encoder–decoder architecture whose defining feature is the use of **skip connections between corresponding encoder and decoder stages**.

**Skip connections**

At multiple resolutions, feature maps from the encoder are concatenated with the corresponding upsampled decoder feature maps. This allows the decoder to combine high-level semantic information with fine-grained spatial details that might otherwise be lost during downsampling.

**Benefits**

Compared with the baseline, U-Net explicitly restores spatial information through its skip connections. This can improve object localization and boundary delineation, particularly for small or thin structures such as poles, traffic signs, and pedestrians.

### 3. DeepLabV3+

**Architecture diagram**

<img src="images/deeplab_v3_arch.png" alt="DeepLabV3+ Architecture" width="800" />

[image src](https://www.researchgate.net/publication/339754839_Semantic_Image_Segmentation_with_Deep_Convolutional_Neural_Networks_and_Quick_Shift) 

DeepLabV3+ is a semantic segmentation architecture that combines **atrous convolutions, Atrous Spatial Pyramid Pooling (ASPP), and low-level feature fusion** to capture multi-scale contextual information while preserving spatial details.

**Atrous convolutions**

Atrous, or dilated, convolution introduces gaps between kernel elements, increasing the effective receptive field without proportionally increasing the kernal size.


**Atrous Spatial Pyramid Pooling (ASPP)**

ASPP processes multiple atrous convolutions through parallel branches using different dilated rates. Each branch captures contextual information at a different spatial scale, and their outputs are combined into a richer feature representation.

This is particularly useful in road scenes, where objects belonging to the same semantic class can appear at different scales. For example, nearby and distant vehicles may occupy very different numbers of pixels.

**Encoder**

The ResNet-50 encoder extracts hierarchical features at different stages. Low-level features retain more spatial detail, while high-level features capture richer semantic information.

The high-level features are passed to ASPP, while the low-level features are preserved for subsequent fusion in the decoder.

**Decoder**

The decoder combines the high-level ASPP output with low-level encoder features. The ASPP features provide rich semantic context, while the low-level features help recover spatial details and refine object boundaries.

**Benefits**

The main advantages of DeepLabV3+ include:

- **Multi-scale context:** ASPP captures information at different spatial scales.
- **Expanded receptive field:** Atrous convolutions capture broader contextual information without increasing in kernal size.
- **Spatial-detail recovery:** Low-level feature fusion helps refine object boundaries and preserve fine-grained details.

These mechanisms make DeepLabV3+ well suited to road-scene segmentation, where objects vary in size and accurate localization is important.

---

## Training Methodology

All three models are evaluated on the same road-scene segmentation task using the CamVid dataset.

### Loss function

The models use multi-class pixel-wise classification, with the loss computed between the predicted logits and the ground-truth class indices.

The loss function is configured to ignore pixels assigned to the ignore index, where applicable.

**Loss function:** Cross-Entropy

### Optimization

- **Optimizer:** AdamW
- **Learning-rate scheduler:** ReduceLROnPlateau
- **Backbone:** ResNet-50
- **Pretrained weights:** ImageNet-pretrained ResNet-50 weights
- **Batch size:** 8
- **Initial Encoder learning rate:** 1e-4
- **Initial Decoder learning rate:** 1e-3
- **Number of epochs:** 50
- **Input image size:** 224*224

<table>
  <tr>
    <td align="center"><b>Cross-Entropy Loss</b></td>
    <td align="center"><b>MIOU</b></td>
    <td align="center"><b>Pixel Accuracy</b></td>
  </tr>
  <tr>
    <td><img src="images/train/train_loss.png" width="100%" /></td>
    <td><img src="images/train/train_miou.png" width="100%"/></td>
    <td><img src="images/train/train_pixel_accuracy.png" width="100%" /></td>
  </tr>
</table>

---

## Evaluation Results

### Test-set comparison

<table>
  <tr>
    <td align="center"><b>Cross-Entropy Loss</b></td>
    <td align="center"><b>Pixel Accuracy</b></td>
    <td align="center"><b>MIOU</b></td>
  </tr>
  <tr>
    <td><img src="evaluation_results/model_comparison/test_loss.png" width="100%" /></td>
    <td><img src="evaluation_results/model_comparison/pixel_accuracy.png" width="100%" /></td>
    <td><img src="evaluation_results/model_comparison/miou.png" width="100%"/></td>
  </tr>
</table>


| Model | Cross-Entropy Loss ↓ | Pixel Accuracy ↑ | mIoU ↑ |
|---|---:|---:|---:|
| Naive Encoder–Decoder | `0.834` | `0.748` | `0.231` |
| U-Net | `0.674` | `0.797` | `0.305` |
| DeepLabV3+ | `0.543` | `0.826` | `0.393` |

The comparison considers the models under the same evaluation pipeline.

---

## Qualitative Predictions

The following example compare models prediction against the input images and ground-truth segmentation masks.

![models prediction](evaluation_results/predictions_visualize/all_models_prediction_231.png)

---

## Project Structure

```text
Road-Scene-Segmentation/
├── configs/
│   ├── naive_config.yml
│   ├── u_net_config.yml
│   ├── deeplab_v3_plus_config.yml
│   └── evaluation_config.yml
│
├── logs/
│   ├── deeplab_v3_plus/
│   ├── evaluation/
│   ├── naive/
│   ├── u_net/
│
├── notebooks/
│   └── EDA.ipynb
|
├── images/
│   ├── naive_encoder_decoder_arch.png
│   ├── u_net_arch.png
│   ├── deeplab_v3_plus_arch.png
│   └── train/
│       ├── train_loss.png
│       ├── val_miou.png
│       └── ...
│
├── evaluation_results/
│   ├── model_comparison/
│   │   ├── model_comparison.csv
│   │   ├── per_class_iou.csv
│   │   └── ...
│   └── predictions_viualize/
│
├── src/
│   ├── data/
│   │   └── camvid_dataset.py
│   ├── eval/
│   │   ├── eval_models.py
│   │   └── visualize_predictions.py
│   ├── models/
│   │   ├── naive_segmentation.py
│   │   ├── u_net.py
│   │   └── deeplab_v3_plus.py
│   ├── train/
│   │   ├── train_deeplab_v3_plus.py
│   │   ├── train_niave.py
│   │   └── train_u_net.py
│   └── utils/
│       ├── logger.py
│       └── train_utils.py
│
├── README.md
├── pyproject.toml
└── uv.lock
```

---


## References

1. **U-Net: Convolutional Networks for Biomedical Image Segmentation** — [Ronneberger et al., 2015](https://arxiv.org/abs/1505.04597).
2. **Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation (DeepLabV3+)** — [Chen et al., 2018](https://arxiv.org/abs/1802.02611).


