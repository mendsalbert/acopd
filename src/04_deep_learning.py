"""Fine-tune EfficientNet-B0 and ViT-B/16 with 5-fold CV."""

import os, json, warnings, pickle, time
warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import timm
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (accuracy_score, f1_score,
                              confusion_matrix, classification_report)

BASE_DIR = Path(__file__).parent.parent
RAW_DIR  = BASE_DIR / "data" / "raw"
OUT_DIR  = BASE_DIR / "results" / "deep_learning"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else \
         "mps"  if torch.backends.mps.is_available() else "cpu"
print(f"[Device] {DEVICE}")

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
SHORT = lambda s: s.replace("Tomato___","").replace(" Two-spotted_spider_mite","")
CLASS_NAMES = [SHORT(c) for c in TOMATO_CLASSES]
NUM_CLASSES = len(TOMATO_CLASSES)

BATCH_SIZE   = 32
N_EPOCHS     = 15
LR           = 1e-4
WEIGHT_DECAY = 1e-4
N_SPLITS     = 5
IMG_SIZE     = 224


class TomatoDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.paths     = image_paths
        self.labels    = labels
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]


TRAIN_TRANSFORMS = T.Compose([
    T.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
    T.RandomCrop(IMG_SIZE),
    T.RandomHorizontalFlip(),
    T.RandomVerticalFlip(),
    T.RandomRotation(30),
    T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

VAL_TRANSFORMS = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def load_dataset_paths():
    all_paths, all_labels = [], []
    for label_idx, cls in enumerate(TOMATO_CLASSES):
        cls_dir = RAW_DIR / cls
        imgs = (list(cls_dir.glob("*.JPG")) + list(cls_dir.glob("*.jpg")) +
                list(cls_dir.glob("*.png")) + list(cls_dir.glob("*.PNG")))
        for p in imgs:
            all_paths.append(str(p))
            all_labels.append(label_idx)
    return all_paths, np.array(all_labels)


def build_model(arch: str, num_classes: int, pretrained=True):
    return timm.create_model(arch, pretrained=pretrained, num_classes=num_classes)


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(imgs)
        loss   = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * imgs.size(0)
        preds      = logits.argmax(dim=1)
        correct    += (preds == labels).sum().item()
        total      += imgs.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    for imgs, labels in loader:
        imgs = imgs.to(device)
        logits = model(imgs)
        preds  = logits.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.numpy())
    return np.array(all_preds), np.array(all_labels)


def cross_validate_model(arch_name, arch_id, all_paths, all_labels, n_splits=N_SPLITS):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    fold_accs, fold_f1s = [], []
    all_preds_cv, all_true_cv = [], []
    history_all = []

    print(f"\n  {'='*50}")
    print(f"  Model: {arch_name}  ({arch_id})")
    print(f"  {'='*50}")

    for fold, (tr_idx, val_idx) in enumerate(skf.split(all_paths, all_labels)):
        print(f"\n  ── Fold {fold+1}/{n_splits} ──")
        tr_paths  = [all_paths[i] for i in tr_idx]
        val_paths = [all_paths[i] for i in val_idx]
        tr_lbl    = all_labels[tr_idx]
        val_lbl   = all_labels[val_idx]

        tr_ds  = TomatoDataset(tr_paths,  tr_lbl,  TRAIN_TRANSFORMS)
        val_ds = TomatoDataset(val_paths, val_lbl, VAL_TRANSFORMS)
        tr_loader  = DataLoader(tr_ds,  batch_size=BATCH_SIZE, shuffle=True,
                                num_workers=0, pin_memory=False)
        val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                                num_workers=0, pin_memory=False)

        model     = build_model(arch_id, NUM_CLASSES).to(DEVICE)
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=N_EPOCHS)

        history = {"train_loss": [], "train_acc": [], "val_acc": [], "val_f1": []}
        best_acc, best_preds, best_true = 0.0, None, None

        for epoch in range(N_EPOCHS):
            t0 = time.time()
            tr_loss, tr_acc = train_one_epoch(model, tr_loader, criterion, optimizer, DEVICE)
            val_preds, val_true = evaluate(model, val_loader, DEVICE)
            val_acc = accuracy_score(val_true, val_preds)
            val_f1  = f1_score(val_true, val_preds, average="macro")
            scheduler.step()

            history["train_loss"].append(tr_loss)
            history["train_acc"].append(tr_acc)
            history["val_acc"].append(val_acc)
            history["val_f1"].append(val_f1)

            if val_acc > best_acc:
                best_acc   = val_acc
                best_preds = val_preds.copy()
                best_true  = val_true.copy()

            print(f"    Ep {epoch+1:2d}/{N_EPOCHS} | "
                  f"loss={tr_loss:.4f}  tr_acc={tr_acc:.4f} | "
                  f"val_acc={val_acc:.4f}  val_F1={val_f1:.4f} | "
                  f"{time.time()-t0:.1f}s")

        fold_accs.append(best_acc)
        fold_f1s.append(f1_score(best_true, best_preds, average="macro"))
        all_preds_cv.extend(best_preds.tolist())
        all_true_cv.extend(best_true.tolist())
        history_all.append(history)

        print(f"  → Fold {fold+1} best: acc={best_acc:.4f}  F1={fold_f1s[-1]:.4f}")

    cm = confusion_matrix(all_true_cv, all_preds_cv)
    cr = classification_report(all_true_cv, all_preds_cv,
                                target_names=CLASS_NAMES, output_dict=True)

    result = {
        "arch": arch_name,
        "fold_accs": fold_accs,
        "fold_f1s":  fold_f1s,
        "mean_acc":  float(np.mean(fold_accs)),
        "std_acc":   float(np.std(fold_accs)),
        "mean_f1":   float(np.mean(fold_f1s)),
        "std_f1":    float(np.std(fold_f1s)),
        "cm":        cm.tolist(),
        "report":    cr,
        "history":   history_all,
        "preds":     all_preds_cv,
        "trues":     all_true_cv,
    }
    print(f"\n  ► {arch_name}: acc={result['mean_acc']:.4f}±{result['std_acc']:.4f}"
          f"  F1={result['mean_f1']:.4f}±{result['std_f1']:.4f}")
    return result


def plot_training_curves(history_all, arch_name, out_path):
    n_epochs = len(history_all[0]["val_acc"])
    val_accs = np.array([h["val_acc"]  for h in history_all])
    val_f1s  = np.array([h["val_f1"]   for h in history_all])
    tr_loss  = np.array([h["train_loss"] for h in history_all])

    ep = np.arange(1, n_epochs + 1)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    for i, (arr, lbl, color) in enumerate([
        (val_accs, "Val Accuracy",   "#4C72B0"),
        (val_f1s,  "Val Macro-F1",   "#DD8452"),
        (tr_loss,  "Train Loss",      "#55A868"),
    ]):
        ax = axes[i]
        mean, std = arr.mean(0), arr.std(0)
        ax.plot(ep, mean, color=color, lw=2, label="Mean")
        ax.fill_between(ep, mean-std, mean+std, alpha=0.2, color=color)
        for fold in arr:
            ax.plot(ep, fold, alpha=0.25, lw=0.8, color=color)
        ax.set_xlabel("Epoch"); ax.set_ylabel(lbl)
        ax.set_title(f"{arch_name} — {lbl}")
        ax.legend(); ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()


def plot_cm(cm, class_names, title, out_path):
    fig, ax = plt.subplots(figsize=(12, 10))
    cm_n = cm.astype(float) / (cm.sum(1, keepdims=True) + 1e-7)
    sns.heatmap(cm_n, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(title)
    plt.xticks(rotation=35, ha="right", fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()


def plot_dl_comparison(results_dict, out_path):
    names  = list(results_dict.keys())
    accs   = [results_dict[n]["mean_acc"] for n in names]
    f1s    = [results_dict[n]["mean_f1"]  for n in names]
    ac_sd  = [results_dict[n]["std_acc"]  for n in names]
    f1_sd  = [results_dict[n]["std_f1"]   for n in names]

    x = np.arange(len(names))
    w = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    b1 = ax.bar(x-w/2, accs, w, yerr=ac_sd, capsize=6, label="Accuracy", color="#4C72B0", alpha=0.85)
    b2 = ax.bar(x+w/2, f1s,  w, yerr=f1_sd, capsize=6, label="Macro F1", color="#DD8452", alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=11)
    ax.set_ylim(0, 1.1); ax.set_ylabel("Score"); ax.legend()
    ax.set_title("Deep Learning Models — 5-fold CV Performance")
    ax.grid(axis="y", alpha=0.3)
    for rect in list(b1)+list(b2):
        h = rect.get_height()
        ax.annotate(f"{h:.3f}", xy=(rect.get_x()+rect.get_width()/2, h),
                    xytext=(0,3), textcoords="offset points", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()


def main():
    print("=" * 60)
    print("Step 4: Deep Learning (CNN + Transformer)")
    print("=" * 60)

    all_paths, all_labels = load_dataset_paths()
    print(f"  Dataset: {len(all_paths)} images, {NUM_CLASSES} classes")
    print(f"  Device:  {DEVICE}")

    models_to_run = [
        ("EfficientNet-B0", "efficientnet_b0"),
        ("ViT-B/16",        "vit_base_patch16_224"),
    ]

    dl_results = {}
    for arch_name, arch_id in models_to_run:
        result = cross_validate_model(arch_name, arch_id,
                                      all_paths, all_labels,
                                      n_splits=N_SPLITS)
        dl_results[arch_name] = result

        plot_training_curves(
            result["history"], arch_name,
            OUT_DIR / f"training_{arch_name.replace('/','-').replace(' ','_')}.png"
        )
        plot_cm(
            np.array(result["cm"]), CLASS_NAMES,
            f"{arch_name} — Confusion Matrix (5-fold CV)",
            OUT_DIR / f"cm_{arch_name.replace('/','-').replace(' ','_')}.png"
        )

    plot_dl_comparison(dl_results, OUT_DIR / "dl_comparison.png")

    with open(OUT_DIR / "dl_results.pkl", "wb") as f:
        pickle.dump(dl_results, f)

    save_summary = {}
    for name, r in dl_results.items():
        save_summary[name] = {
            "mean_acc": r["mean_acc"], "std_acc": r["std_acc"],
            "mean_f1":  r["mean_f1"],  "std_f1":  r["std_f1"],
            "fold_accs": r["fold_accs"], "fold_f1s": r["fold_f1s"],
        }
    with open(OUT_DIR / "dl_results.json", "w") as f:
        json.dump(save_summary, f, indent=2)

    print("\n  ═══ Summary ═══")
    print(f"  {'Model':<18} {'Acc':>8} {'±':>5} {'F1':>8} {'±':>5}")
    for name, r in dl_results.items():
        print(f"  {name:<18} {r['mean_acc']:>8.4f} {r['std_acc']:>5.4f} "
              f"{r['mean_f1']:>8.4f} {r['std_f1']:>5.4f}")
    print("\nDone.")


if __name__ == "__main__":
    main()
