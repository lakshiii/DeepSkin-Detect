"""Shared paths, settings, datasets and helpers for all DeepSkin-Detect notebooks."""
import os, json, random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision import tv_tensors
from torchvision.transforms import v2

def _find_root():
    if os.environ.get("DEEPSKIN_ROOT"):
        return Path(os.environ["DEEPSKIN_ROOT"]).resolve()
    here = Path.cwd().resolve()
    for p in (here, *here.parents):
        if (p / "02_Notebooks").is_dir():
            return p
    raise RuntimeError("Run from inside DeepSkin-Detect/02_Notebooks or set DEEPSKIN_ROOT.")


ROOT = _find_root()
# Images are large. On Colab keep them on the local disk; models and results stay in ROOT.
DATA = Path(os.environ.get("DEEPSKIN_DATA", ROOT / "01_Dataset"))
RAW, IMAGES, MASKS = DATA / "original_downloads", DATA / "images", DATA / "masks"
META = ROOT / "01_Dataset" / "metadata"
MODELS, RESULTS, REPORT = ROOT / "03_Models", ROOT / "04_Results", ROOT / "05_Research_Report"
DET, SEG = RESULTS / "Detection", RESULTS / "Segmentation"
CLS, XAI = RESULTS / "Classification", RESULTS / "Explainability"
PRED_MASKS = SEG / "predicted_masks"
for d in (RAW, IMAGES, MASKS, META, MODELS / "YOLO", MODELS / "UNet", MODELS / "EfficientNet",
          DET, SEG, CLS, XAI, PRED_MASKS, REPORT):
    d.mkdir(parents=True, exist_ok=True)

SPLITS = ("train", "val", "test")
CLASSES = ["nevus", "melanoma", "seborrheic_keratosis"]
EXPERIMENTS = {"A_original": "Original image", "B_crop": "Lesion crop", "C_segmentation": "Segmentation-guided"}
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
WORKERS = 0 if os.name == "nt" else min(4, os.cpu_count() or 1)
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

CFG = dict(
    cache_long_side=768,
    yolo_weights="yolo11n.pt", yolo_imgsz=640, yolo_epochs=50, yolo_batch=16, yolo_conf=0.25,
    unet_size=256, unet_epochs=60, unet_batch=16, unet_lr=3e-4, unet_width=32,
    cls_size=224, cls_epochs=30, cls_batch=32, cls_lr=1e-4, patience=8,
    cls_seeds=[42],            # use [42, 123, 2024] for the final paper
    region_source="predicted", # "predicted" (real pipeline) or "ground_truth" (upper-bound ablation)
    crop_margin=0.10,
)


def seed_everything(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def read_rgb(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_mask(path):
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(f"Cannot read mask: {path}")
    return (m > 127).astype(np.uint8)


def write_png(path, array):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), array):
        raise IOError(f"Could not write {path}")


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2))


def load_manifest(processed=True):
    name = "manifest_processed.csv" if processed else "manifest.csv"
    path = META / name
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run the earlier notebooks first.")
    df = pd.read_csv(path)
    missing = [p for p in df.image if not (DATA / p).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images are missing under {DATA}. Re-run notebooks 01 and 02.")
    return df


def bbox_from_mask(mask):
    """Box (x1, y1, x2, y2) of the largest connected lesion region, or None."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n <= 1:
        return None
    x, y, w, h = stats[1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]), :4]
    return int(x), int(y), int(x + w), int(y + h)


def expand_box(box, shape, margin):
    x1, y1, x2, y2 = box
    mx, my = int((x2 - x1) * margin), int((y2 - y1) * margin)
    h, w = shape[:2]
    return max(0, x1 - mx), max(0, y1 - my), min(w, x2 + mx), min(h, y2 + my)


class RegionProvider:
    """Builds the classifier input for experiments A, B and C."""
    def __init__(self, source=None):
        self.source = source or CFG["region_source"]
        self.boxes = {}
        if self.source == "predicted":
            path = DET / "predicted_boxes.csv"
            if not path.exists():
                raise FileNotFoundError("Run notebook 03 first (predicted_boxes.csv).")
            for r in pd.read_csv(path).itertuples():
                if not np.isnan(r.x1):
                    self.boxes[r.image_id] = (int(r.x1), int(r.y1), int(r.x2), int(r.y2))

    def mask(self, row):
        if self.source == "predicted":
            return read_mask(PRED_MASKS / f"{row['image_id']}.png")
        return read_mask(DATA / row["mask"])

    def crop_box(self, row, shape):
        if self.source == "predicted":
            box = self.boxes.get(row["image_id"])
        else:
            box = bbox_from_mask(read_mask(DATA / row["mask"]))
        if box is None:                         # no detection: fall back to the full image
            return 0, 0, shape[1], shape[0]
        return expand_box(box, shape, CFG["crop_margin"])

    def get(self, row, experiment):
        img = read_rgb(DATA / row["image"])
        if experiment == "A_original":
            return img
        if experiment == "B_crop":
            x1, y1, x2, y2 = self.crop_box(row, img.shape)
            return img[y1:y2, x1:x2]
        if experiment == "C_segmentation":
            mask = self.mask(row)
            if mask.sum() == 0:                 # empty mask: fall back to the full image
                return img
            k = max(3, int(0.03 * max(mask.shape)) | 1)
            mask = cv2.dilate(mask, np.ones((k, k), np.uint8))  # keep the lesion border
            fill = (np.array(MEAN) * 255).astype(np.uint8)
            return np.where(mask[..., None] > 0, img, fill)
        raise ValueError(experiment)


def image_transform(size, train):
    ops = [v2.Resize((size, size), antialias=True)]
    if train:
        ops += [v2.RandomHorizontalFlip(), v2.RandomVerticalFlip(),
                v2.RandomAffine(degrees=30, translate=(0.05, 0.05), scale=(0.9, 1.1)),
                v2.ColorJitter(0.15, 0.15, 0.10, 0.02)]
    ops += [v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)]
    return v2.Compose(ops)


def to_image_tensor(rgb):
    return tv_tensors.Image(torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1))


class SegmentationDataset(Dataset):
    def __init__(self, df, train=False):
        self.rows = df.to_dict("records")
        self.tf = image_transform(CFG["unet_size"], train)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        img = to_image_tensor(read_rgb(DATA / row["image"]))
        mask = tv_tensors.Mask(torch.from_numpy(read_mask(DATA / row["mask"]))[None])
        img, mask = self.tf(img, mask)          # identical geometry for image and mask
        return img, mask.float(), i


class LesionDataset(Dataset):
    def __init__(self, df, experiment, provider, train=False):
        self.rows = df.to_dict("records")
        self.experiment, self.provider = experiment, provider
        self.tf = image_transform(CFG["cls_size"], train)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        img = to_image_tensor(self.provider.get(row, self.experiment))
        return self.tf(img), int(row["label"]), i


def build_efficientnet(pretrained=True):
    from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = efficientnet_b0(weights=weights)
    model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, len(CLASSES))
    return model


def load_classifier(experiment, seed=None):
    seed = CFG["cls_seeds"][0] if seed is None else seed
    model = build_efficientnet(pretrained=False)
    state = torch.load(MODELS / "EfficientNet" / f"{experiment}_seed{seed}.pt", map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)
    return model.to(DEVICE).eval()
