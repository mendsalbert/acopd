"""Preprocess tomato leaf images: CLAHE, leaf segmentation, disease ROI."""

import json, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

BASE_DIR = Path(__file__).parent.parent
RAW_DIR  = BASE_DIR / "data" / "raw"
PROC_DIR = BASE_DIR / "data" / "processed"
VIS_DIR  = BASE_DIR / "results" / "conventional"

TOMATO_CLASSES = [
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]

CLASS_SHORT = {c: c.replace("Tomato___","").replace(" ","_") for c in TOMATO_CLASSES}


def apply_clahe(img_bgr):
    """Bump contrast via CLAHE on the L channel."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2Lab)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l)
    lab_eq = cv2.merge([l_eq, a, b])
    return cv2.cvtColor(lab_eq, cv2.COLOR_Lab2BGR)


def segment_leaf(img_bgr):
    """HSV threshold to pull the leaf off the background. Returns a binary mask."""
    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    # healthy tissue sits in the green/yellow-green range
    lower_green = np.array([20,  30,  30])
    upper_green = np.array([100, 255, 255])
    mask_green  = cv2.inRange(img_hsv, lower_green, upper_green)

    # diseased spots tend to be browner
    lower_brown = np.array([5,  20, 20])
    upper_brown = np.array([25, 255, 255])
    mask_brown  = cv2.inRange(img_hsv, lower_brown, upper_brown)

    mask = cv2.bitwise_or(mask_green, mask_brown)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask   = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)
    mask   = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel, iterations=2)

    # keep the biggest blob; fall back to full mask if it's tiny
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n_labels > 1:
        largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        clean_mask = np.zeros_like(mask)
        clean_mask[labels == largest] = 255
        if stats[largest, cv2.CC_STAT_AREA] < 0.10 * mask.size:
            clean_mask = mask
        mask = clean_mask

    return mask


def detect_disease_roi(img_bgr, leaf_mask):
    """Find discolored / necrotic spots inside the leaf."""
    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(img_hsv)

    low_sat   = cv2.inRange(s, 0, 60)  # bleached / yellow
    high_sat_brown = cv2.inRange(img_hsv,
                                  np.array([0,  60, 30]),
                                  np.array([30, 255, 220]))  # brown lesions
    dark_necrosis = cv2.inRange(v, 0, 60)

    disease = cv2.bitwise_or(low_sat, high_sat_brown)
    disease = cv2.bitwise_or(disease, dark_necrosis)
    disease = cv2.bitwise_and(disease, leaf_mask)

    kernel  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    disease = cv2.morphologyEx(disease, cv2.MORPH_CLOSE, kernel, iterations=2)
    disease = cv2.morphologyEx(disease, cv2.MORPH_OPEN,  kernel, iterations=1)

    return disease


def preprocess_image(img_path):
    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None:
        return None, None, None
    img_bgr   = cv2.resize(img_bgr, (256, 256))
    enhanced  = apply_clahe(img_bgr)
    leaf_mask = segment_leaf(enhanced)
    disease_mask = detect_disease_roi(enhanced, leaf_mask)
    return enhanced, leaf_mask, disease_mask


def save_visualization_grid(sample_images, sample_classes, out_path, n_per_class=2):
    rows = min(len(sample_images), 10)
    fig, axes = plt.subplots(rows, 3, figsize=(10, rows * 2.5))
    if rows == 1:
        axes = axes[np.newaxis, :]

    for i, (img_bgr, leaf_m, dis_m, cname) in enumerate(sample_images[:rows]):
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        overlay = img_rgb.copy()
        contours, _ = cv2.findContours(leaf_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR), contours, -1, (0,255,0), 2)
        overlay = cv2.cvtColor(cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR), cv2.COLOR_BGR2RGB)

        axes[i, 0].imshow(img_rgb);    axes[i, 0].set_title(cname[:25], fontsize=7)
        axes[i, 1].imshow(overlay);    axes[i, 1].set_title("Leaf Segm.", fontsize=7)
        dis_vis = np.zeros((*dis_m.shape, 3), dtype=np.uint8)
        dis_vis[leaf_m > 0] = [0, 180, 0]
        dis_vis[dis_m  > 0] = [255, 60, 60]
        axes[i, 2].imshow(dis_vis);    axes[i, 2].set_title("Disease ROI", fontsize=7)

    for ax in axes.ravel():
        ax.axis("off")

    plt.suptitle("Preprocessing & Segmentation Pipeline", fontsize=12, y=1.01)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  → Saved visualization: {out_path}")


def main():
    print("=" * 60)
    print("Step 1: Preprocessing & Segmentation")
    print("=" * 60)
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    VIS_DIR.mkdir(parents=True, exist_ok=True)

    metadata = {}
    sample_images = []
    total_ok, total_fail = 0, 0

    for cls in TOMATO_CLASSES:
        cls_dir  = RAW_DIR / cls
        out_dir  = PROC_DIR / cls
        out_dir.mkdir(parents=True, exist_ok=True)

        imgs = sorted(cls_dir.glob("*.JPG")) + sorted(cls_dir.glob("*.jpg")) + \
               sorted(cls_dir.glob("*.png")) + sorted(cls_dir.glob("*.PNG"))
        print(f"\n  Processing {CLASS_SHORT[cls]} ({len(imgs)} images)...")

        cls_meta = []
        for img_path in tqdm(imgs, desc=f"  {CLASS_SHORT[cls][:20]}", leave=False):
            enhanced, leaf_m, dis_m = preprocess_image(img_path)
            if enhanced is None:
                total_fail += 1
                continue

            leaf_px   = int(np.sum(leaf_m > 0))
            dis_px    = int(np.sum(dis_m  > 0))
            leaf_pct  = round(leaf_px / (256*256) * 100, 2)
            dis_pct   = round(dis_px  / max(leaf_px, 1) * 100, 2)

            out_img_path = out_dir / img_path.name
            cv2.imwrite(str(out_img_path), enhanced)

            cls_meta.append({
                "file": str(out_img_path.relative_to(BASE_DIR)),
                "original": str(img_path.relative_to(BASE_DIR)),
                "class": cls,
                "leaf_pct": leaf_pct,
                "disease_pct": dis_pct,
            })
            total_ok += 1

            if len([s for s in sample_images if s[3] == CLASS_SHORT[cls]]) == 0:
                sample_images.append((enhanced, leaf_m, dis_m, CLASS_SHORT[cls]))

        metadata[cls] = cls_meta
        print(f"    → {len(cls_meta)} OK | avg leaf: "
              f"{np.mean([m['leaf_pct'] for m in cls_meta]):.1f}% | "
              f"avg disease ROI: {np.mean([m['disease_pct'] for m in cls_meta]):.1f}%")

    meta_path = PROC_DIR / "metadata.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"\n  Metadata saved: {meta_path}")

    vis_path = VIS_DIR / "01_preprocessing_samples.png"
    save_visualization_grid(sample_images, None, vis_path)

    print(f"\n  Total processed: {total_ok}  |  Failed: {total_fail}")
    print("Done.")


if __name__ == "__main__":
    main()
