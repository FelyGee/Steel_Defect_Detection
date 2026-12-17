[README.md](https://github.com/user-attachments/files/36480642/README.md)
# Steel Surface Defect Classification and Detection on Severstal

A controlled comparison of CNN and transformer models for steel-strip defect classification and detection, with ablations, error analysis and Grad-CAM. Course project for *Neural Networks and Deep Learning*.

**Authors:** Felicity Gezah and Shelton Zvibodo 

All results are **validation-split** results. The held-out test split was created but never evaluated (see [Limitations](#limitations)).

## What this project does

The [Severstal Steel Defect Detection](https://www.kaggle.com/c/severstal-steel-defect-detection) dataset has 12,568 grayscale strip images (1600×256 px) with pixel masks for four defect classes. About 47% of the images are defect free. The project asks:

1. How do ResNet-18, ConvNeXt-T and Swin-T compare for image-level multi-label classification under one fixed protocol with several seeds?
2. How much do ImageNet pretraining and imbalance-aware losses matter?
3. How do YOLOv8s and YOLO26s compare for detection with boxes derived from the masks?
4. Which defects are hard to find, and which measurable properties explain it?

## Key results (validation split)

**Classification** (mean ± std over 3 seeds, one NVIDIA T4):

|Model|mAP|Class 2 AP|Parameters|Inference (img/s)|
|-|-|-|-|-|
|ResNet-18|0.952 ± 0.002|0.899|11.2 M|556|
|ConvNeXt-T|0.966 ± 0.002|0.942|27.8 M|154|
|Swin-T|0.967 ± 0.003|0.930|27.5 M|105|

ConvNeXt-T and Swin-T are statistically tied. ResNet-18 is about 1.4 points lower, with a bootstrap interval that only just includes zero.

**Ablations** (ResNet-18 and Swin-T for pretraining; ResNet-18 for the loss):

* Training from scratch drops mAP to 0.644 (ResNet-18) and 0.626 (Swin-T), hurting the rare classes most.
* Inverse-frequency loss weighting raises class-2 recall from 0.74 to 0.97 but cuts precision from 0.885 to 0.550 and lowers AP. Focal loss is indistinguishable from plain BCE.

**Detection** (mean of 2 seeds; image size 1024, 30 epochs):

|Model|mAP@0.5|mAP@0.5:0.95|
|-|-|-|
|YOLOv8s|0.609|0.321|
|YOLO26s|0.643|0.346|

YOLO26s is higher in every run pair, but with two seeds the advantage is suggestive, not proven. An RT-DETR-L run diverged to NaN after four epochs and is reported as a failure, not as a comparison.

**Error analysis:** detection errors are mostly misses (20–37% of defects per class), not class confusion (0.1–3%). Larger, higher-contrast defects with a tight box fit are found more often. Grad-CAM heat from ResNet-18 and ConvNeXt-T concentrates on the labeled defect, while Swin-T's last-stage maps are diffuse and not informative at that resolution.

## About the classes

The competition labels the classes only as 1–4 and never published their physical meaning. Community descriptions by appearance (not official names) are: class 1 small spots, class 2 thin linear marks, class 3 larger linear defects, class 4 large patches. The measured box statistics in the paper (Table I) are consistent with that, but the names are not established. This project describes the classes by appearance and measured properties only.

## Repository contents

|File|Purpose|
|-|-|
|`week1\_severstal\_prep\_and\_baselines.ipynb`|Mask decoding, derived boxes, EDA, seeded split, YOLO-format export, ResNet-18 and YOLOv8s baselines|
|`week2\_classification\_comparison.ipynb`|Learning-rate sweep, 3-model × 3-seed comparison, pretrained-vs-scratch ablation, bootstrap intervals|
|`week3a\_imbalance\_ablation.ipynb`|BCE vs weighted vs focal loss (ResNet-18)|
|`week3b\_detection\_comparison.ipynb`|YOLO26s / RT-DETR-L (and YOLOv8s) training and evaluation with Ultralytics|
|`week4a\_error\_analysis.ipynb`|CPU-only error analysis: outcome taxonomy, recall vs defect properties, regression, classification errors|
|`week4b\_gradcam.ipynb`|Grad-CAM for the three classifiers with enrichment statistics|
|`Severstal\_IEEE\_paper.docx`|IEEE-style paper|

## Setup and how to reproduce

The notebooks were run on **Kaggle** (one Tesla T4). Logged versions: Ultralytics 8.4.223, PyTorch 2.11.0, Python 3.13. The detection notebook installs Ultralytics 8.4.223 itself.

**Data is not included.** Join the competition on Kaggle, accept its rules, and attach the competition data to each notebook.

Run the notebooks in this order. Each later notebook finds its inputs automatically, either from attached Kaggle datasets or from unpacked zips:

|Step|Notebook|GPU|Needs|Produces|
|-|-|-|-|-|
|1|week 1|yes (long: \~2 h YOLO cell)|competition data|`splits.csv`, `boxes.csv`, baselines|
|2|week 2|yes (several hours)|competition data, `splits.csv`|`results.csv`, predictions, seed-0 checkpoints|
|3|week 3a|yes (\~1.5 h)|same as step 2|imbalance results|
|4|week 3b|yes (\~2–3 h per detector)|competition data, `splits.csv`|detection results, `best.pt`, `predictions.json`|
|5|week 4a|no|zips from steps 2 and 4|tables and figures|
|6|week 4b|yes (\~10 min)|week-2 checkpoints, `boxes.csv`, `splits.csv`|Grad-CAM statistics|

Practical notes:

* **Use "Save \& Run All (Commit)" for long runs** and download the output zip straight away. Kaggle's working folder may not persist after an interactive session ends.
* The split is fixed (seed 42, 70/15/15, stratified on the class combination) and is rebuilt identically by every notebook if `splits.csv` is not attached. Keep the original `splits.csv` anyway, to be sure of an identical split.
* **Detection runs used small edits** to the week-3b notebook. Seed 1 of YOLO26s and YOLOv8s needs `run\_detector(name, seed=SEED)` with the seed added to the run tag. The seed-42 YOLOv8s run comes from the week-1 notebook, with identical settings. The RT-DETR-L setting (batch 4, 20 epochs) is the one that diverged.

## Protocol

* **Classification:** 224×896 grayscale input, flips only, AdamW (weight decay 0.05), one-epoch warm-up then cosine decay, batch 32, 10 epochs, mixed precision, best-validation-mAP checkpoint. Learning rate per model from a 5-epoch sweep (ResNet-18 3e-3, ConvNeXt-T 3e-5, Swin-T 1e-4). Seeds 0, 1, 2.
* **Detection:** Ultralytics defaults, image size 1024, 30 epochs, batch 16 (effective 64), COCO-pretrained checkpoints, seeds 42 and 1. Boxes are derived from the masks (7×7 dilation, connected components, minimum 25 pixels): 18,568 boxes in total.
* **Statistics:** mean ± std over seeds; paired bootstrap over validation images (1,000 resamples) for classifier differences.

## Limitations

* All numbers are validation results. The validation split also selected epochs, learning rates and operating thresholds, so numbers are somewhat optimistic. There is a single split, and neighboring strips may leak.
* Two seeds per detector and three per classifier. Class 2 has only 36 validation images and 41 validation boxes, so its results are noisy.
* Boxes derived from masks fit thin or irregular defects poorly, which understates detector quality.
* Short budgets (10 and 30 epochs); the 5-epoch learning-rate sweep favors fast-converging rates; ConvNeXt-T's best rate is at its grid edge; scratch runs reuse pretrained learning rates; imbalance losses were not re-tuned.
* Pretrained checkpoints are the timm defaults and may differ in pretraining data, so architecture and pretraining are confounded. Detectors use the library's default recipe.
* ConvNeXt-T was not included in the pretraining ablation, for budget reasons.
* RT-DETR-L diverged and gives no comparison. Swin-T Grad-CAM was analyzed at one layer only.

## Data citation

Severstal: Steel Defect Detection. Kaggle, 2019. https://www.kaggle.com/c/severstal-steel-defect-detection

## Acknowledgments

Built with PyTorch, [timm](https://github.com/huggingface/pytorch-image-models) and [Ultralytics](https://github.com/ultralytics/ultralytics), on Kaggle notebooks.

