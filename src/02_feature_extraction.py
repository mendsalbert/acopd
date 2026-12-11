"""Extract texture, color, and shape features from preprocessed leaf images."""

import json, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import cv2
import pickle
from tqdm import tqdm
from scipy.stats import skew, kurtosis
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern, hog
from skimage.filters import gabor_kernel
from scipy.ndimage import convolve

BASE_DIR = Path(__file__).parent.parent
PROC_DIR = BASE_DIR / "data" / "processed"
OUT_DIR  = BASE_DIR / "data"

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

GLCM_DISTANCES = [1, 2, 3, 5, 8]
GLCM_ANGLES    = [0, np.pi/4, np.pi/2, 3*np.pi/4]
GLCM_PROPS     = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]


def extract_glcm(gray):
    # 64 levels is plenty and much faster than full 256
    gray_q = (gray / 4).astype(np.uint8)
    gray_q = np.clip(gray_q, 0, 63)
    glcm   = graycomatrix(gray_q, distances=GLCM_DISTANCES, angles=GLCM_ANGLES,
                          levels=64, symmetric=True, normed=True)
    feats = []
    for prop in GLCM_PROPS:
        vals = graycoprops(glcm, prop)
        feats.extend(vals.ravel().tolist())
    return feats, [f"glcm_{p}_d{d}_a{i}"
                   for p in GLCM_PROPS
                   for d in GLCM_DISTANCES
                   for i in range(len(GLCM_ANGLES))]


LBP_PARAMS = [(1, 8), (2, 16), (3, 24)]


def extract_lbp(gray):
    feats, names = [], []
    for r, p in LBP_PARAMS:
        lbp   = local_binary_pattern(gray, p, r, method="uniform")
        n_bins = p + 2
        hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins), density=True)
        feats.extend(hist.tolist())
        names.extend([f"lbp_r{r}_bin{b}" for b in range(n_bins)])
    return feats, names


def extract_hog(gray):
    img_resized = cv2.resize(gray, (128, 128))
    fd = hog(img_resized, orientations=9, pixels_per_cell=(16, 16),
             cells_per_block=(2, 2), block_norm="L2-Hys",
             feature_vector=True)
    names = [f"hog_{i}" for i in range(len(fd))]
    return fd.tolist(), names


GABOR_FREQS  = [0.05, 0.10, 0.20, 0.35, 0.50]
GABOR_THETAS = [i * np.pi / 8 for i in range(8)]


def build_gabor_kernels():
    kernels = []
    for freq in GABOR_FREQS:
        for theta in GABOR_THETAS:
            k = gabor_kernel(freq, theta=theta, sigma_x=1, sigma_y=1)
            kernels.append(k)
    return kernels


GABOR_KERNELS = build_gabor_kernels()


def extract_gabor(gray):
    img = gray.astype(np.float32) / 255.0
    feats, names = [], []
    for i, k in enumerate(GABOR_KERNELS):
        resp = np.sqrt(convolve(img, np.real(k))**2 + convolve(img, np.imag(k))**2)
        feats.extend([float(resp.mean()), float(resp.std())])
        names.extend([f"gabor_{i}_mean", f"gabor_{i}_std"])
    return feats, names


COLOR_BINS = 16


def extract_color_histograms(img_bgr):
    feats, names = [], []

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    for ci, cname in enumerate(["H", "S", "V"]):
        rng = (0, 180) if ci == 0 else (0, 256)
        hist = cv2.calcHist([hsv], [ci], None, [COLOR_BINS], rng)
        hist = hist.ravel() / (hist.sum() + 1e-7)
        feats.extend(hist.tolist())
        names.extend([f"hsv_{cname}_bin{b}" for b in range(COLOR_BINS)])

    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2Lab)
    for ci, cname in enumerate(["L", "a", "b"]):
        hist = cv2.calcHist([lab], [ci], None, [COLOR_BINS], [0, 256])
        hist = hist.ravel() / (hist.sum() + 1e-7)
        feats.extend(hist.tolist())
        names.extend([f"lab_{cname}_bin{b}" for b in range(COLOR_BINS)])

    return feats, names


def extract_stats(img_bgr):
    feats, names = [], []
    channels = {
        "B": img_bgr[:,:,0].ravel().astype(float),
        "G": img_bgr[:,:,1].ravel().astype(float),
        "R": img_bgr[:,:,2].ravel().astype(float),
    }
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2Lab)
    channels["S"]  = hsv[:,:,1].ravel().astype(float)
    channels["V"]  = hsv[:,:,2].ravel().astype(float)
    channels["La"] = lab[:,:,1].ravel().astype(float)
    channels["Lb"] = lab[:,:,2].ravel().astype(float)

    for cname, arr in channels.items():
        for stat_name, val in [
            ("mean",  arr.mean()),
            ("std",   arr.std()),
            ("skew",  float(skew(arr))),
            ("kurt",  float(kurtosis(arr))),
            ("p10",   float(np.percentile(arr, 10))),
            ("p25",   float(np.percentile(arr, 25))),
            ("p50",   float(np.percentile(arr, 50))),
            ("p75",   float(np.percentile(arr, 75))),
            ("p90",   float(np.percentile(arr, 90))),
        ]:
            feats.append(float(val))
            names.append(f"stat_{cname}_{stat_name}")

    return feats, names


def extract_all_features(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    all_feats, all_names = [], []

    for fn in [
        lambda: extract_glcm(gray),
        lambda: extract_lbp(gray),
        lambda: extract_hog(gray),
        lambda: extract_gabor(gray),
        lambda: extract_color_histograms(img_bgr),
        lambda: extract_stats(img_bgr),
    ]:
        f, n = fn()
        all_feats.extend(f)
        all_names.extend(n)

    return np.array(all_feats, dtype=np.float32), all_names


def main():
    print("=" * 60)
    print("Step 2: Feature Extraction")
    print("=" * 60)

    X, y, files = [], [], []
    feature_names = None

    with open(PROC_DIR / "metadata.json") as f:
        metadata = json.load(f)

    for label_idx, cls in enumerate(TOMATO_CLASSES):
        entries = metadata.get(cls, [])
        print(f"  Extracting from {cls.replace('Tomato___','')} ({len(entries)} images)...")

        for entry in tqdm(entries, desc=f"  {cls[:25]}", leave=False):
            img_path = BASE_DIR / entry["file"]
            img_bgr  = cv2.imread(str(img_path))
            if img_bgr is None:
                continue
            img_bgr = cv2.resize(img_bgr, (256, 256))

            try:
                feats, names = extract_all_features(img_bgr)
            except Exception as e:
                print(f"    ✗ {img_path.name}: {e}")
                continue

            X.append(feats)
            y.append(label_idx)
            files.append(str(entry["file"]))

            if feature_names is None:
                feature_names = names

    X = np.array(X)
    y = np.array(y)

    print(f"\n  Feature matrix: {X.shape[0]} samples × {X.shape[1]} features")
    print(f"  Label distribution: { {TOMATO_CLASSES[i].replace('Tomato___',''): int((y==i).sum()) for i in range(10)} }")

    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    out = {
        "X": X.tolist(),
        "y": y.tolist(),
        "files": files,
        "feature_names": feature_names,
        "class_names": TOMATO_CLASSES,
    }
    out_path = OUT_DIR / "features.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(out, f)
    print(f"\n  Saved: {out_path}")
    print(f"  Feature groups: GLCM({len([n for n in feature_names if n.startswith('glcm')])}), "
          f"LBP({len([n for n in feature_names if n.startswith('lbp')])}), "
          f"HOG({len([n for n in feature_names if n.startswith('hog')])}), "
          f"Gabor({len([n for n in feature_names if n.startswith('gabor')])}), "
          f"Color({len([n for n in feature_names if n.startswith('hsv') or n.startswith('lab')])}), "
          f"Stats({len([n for n in feature_names if n.startswith('stat')])})")
    print("Done.")


if __name__ == "__main__":
    main()
