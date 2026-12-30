# DeepSkin-Detect
### Skin lesion detection, segmentation and classification with explainable deep learning

> **Research prototype. Not a medical device. Do not use it for diagnosis or treatment decisions.**

## Overview
DeepSkin-Detect analyses dermoscopic images in four stages: it locates the lesion (YOLO11n), outlines it
(U-Net), classifies it as nevus, melanoma or seborrheic keratosis (EfficientNet-B0), and shows which regions
influenced the prediction (Grad-CAM).

**Research question:** Does segmentation-guided classification improve classification performance and
explanation consistency compared with using the original image?

**Short answer from this study:** no statistically clear improvement in classification was found.

```mermaid
flowchart TD
    I[Dermoscopic image] --> P[Data checks and preprocessing]
    P --> A[A: original image]
    P --> B[YOLO11n box<br>B: lesion crop]
    P --> C[U-Net mask<br>C: segmentation-guided]
    A --> E[EfficientNet-B0<br>trained separately for A, B, C]
    B --> E
    C --> E
    E --> G[Grad-CAM, metrics, error analysis]
```

## Dataset
[ISIC 2017](https://challenge.isic-archive.com/data/) with its official train, validation and test splits
(2,731 images after file and duplicate checks). The dataset is not included in this repository.
Detection boxes are derived from the segmentation masks.

## Method
| Stage | Model | Notes |
|---|---|---|
| Detection | YOLO11n | 640 px, up to 50 epochs, early stopping |
| Segmentation | U-Net | 256 px, BCE + Dice loss, up to 60 epochs |
| Classification | EfficientNet-B0 (ImageNet pretrained) | 224 px, class-weighted loss, up to 30 epochs |
| Explainability | Grad-CAM | scored against ground-truth lesion masks |

Three classifier inputs were compared under the same settings:
**A** original image, **B** lesion crop (from YOLO), **C** segmentation-guided image (from U-Net).

## Results (test set, one seed)

### Detection and segmentation
| Metric | Value |
|---|---|
| mAP@50 | 0.940 |
| mAP@50-95 | 0.605 |
| Precision / Recall | 0.913 / 0.892 |
| Dice | 0.838 |
| IoU | 0.751 |

### Classification (macro averages over three classes)
| Input | F1 | Sensitivity | ROC-AUC | Melanoma sensitivity |
|---|---|---|---|---|
| A: original | 0.648 | 0.686 | **0.875** | 0.496 |
| B: crop | 0.601 | 0.679 | 0.822 | **0.590** |
| C: segmentation | **0.667** | **0.703** | 0.850 | 0.564 |

Paired bootstrap, macro-F1 difference from A (95% interval):
- C - A: +0.020 (-0.023 to 0.065), not significant
- B - A: -0.046 (-0.089 to -0.001), marginally worse

### Explainability
| Input | Heatmap energy inside lesion | Hottest point inside lesion | Heatmap IoU | Flip consistency |
|---|---|---|---|---|
| A | 0.544 | 0.852 | 0.343 | 0.922 |
| B | 0.838 | 0.902 | 0.191 | 0.835 |
| C | 0.603 | 0.889 | 0.357 | 0.904 |

B and C remove background by design, which raises lesion-focus scores partly by construction.

### Examples
![Detection](assets/examples.png.png)
![Segmentation](assets/best_worst.png.png)
![Confusion matrices](assets/confusion_matrices.png.png)
![ROC curves](assets/roc_curves.png.png)
![Grad-CAM](assets/gradcam_examples.png.png)

## Relevance to healthcare
At its current stage this is **early research**, and its value is as a foundation and a source of evidence:
- **Lesion localisation and outlining** performed well on this test set and could support research tools for
  measuring or reviewing lesions.
- **Visual explanations** help researchers check whether a model looks at the lesion or at artefacts.
- **The comparison result** suggests that isolating the lesion alone may not improve classification, which is
  useful for designing later studies.
- **The measured weakness** matters: about 41-50% of melanomas were missed, so the system is not suitable
  for screening or diagnosis.

Clinical use would require much better melanoma sensitivity, external validation, prospective study,
dermatologist review and regulatory approval.

## Limitations
- One random seed and one dataset, with no external validation.
- Small, imbalanced data with few melanoma examples.
- Regions for training images were predicted by models trained on those images.
- Limited information on skin-tone diversity; possible image artefacts (rulers, ink, dark corners).
- Grad-CAM is coarse and does not prove clinical reasoning.

## Future work
1. Repeat with three random seeds.
2. Add de-duplicated melanoma images from other ISIC releases.
3. Give the classifier the image and mask together.
4. Fuse full-image and lesion-crop features.
5. Choose a melanoma decision threshold on the validation set and report the false-alarm cost.
6. Check probability calibration.
7. Validate externally, including a range of skin tones.
8. Ask dermatologists to review errors and heatmaps.

## How to run
```bash
pip install -r requirements.txt
```
Run the notebooks in `02_Notebooks/` in order, 01 to 08. A GPU is recommended. Settings are in
`02_Notebooks/deepskin_utils.py`.

```
02_Notebooks/   notebooks and shared code
assets/         figures used in this README
requirements.txt
```

## References
- Codella et al., Skin Lesion Analysis Toward Melanoma Detection, arXiv:1710.05006
- Ronneberger et al., U-Net, arXiv:1505.04597
- Tan and Le, EfficientNet, arXiv:1905.11946
- Selvaraju et al., Grad-CAM, arXiv:1610.02391
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)

## Author
Lakshitha A
