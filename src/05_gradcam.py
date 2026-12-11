"""Grad-CAM for EfficientNet and a feature-map proxy for ViT."""

import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import torch
import timm
import torchvision.transforms as T

BASE_DIR = Path(__file__).parent.parent
RAW_DIR  = BASE_DIR / "data" / "raw"
OUT_DIR  = BASE_DIR / "results" / "deep_learning"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else \
         "mps"  if torch.backends.mps.is_available() else "cpu"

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

IMG_SIZE = 224
TRANSFORM = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class GradCAM:
    def __init__(self, model, target_layer):
        self.model  = model
        self.grads  = None
        self.acts   = None
        self.handle_f = target_layer.register_forward_hook(self._save_acts)
        self.handle_b = target_layer.register_full_backward_hook(self._save_grads)

    def _save_acts(self, module, inp, out):
        self.acts = out.detach()

    def _save_grads(self, module, grad_in, grad_out):
        self.grads = grad_out[0].detach()

    def generate(self, img_tensor, class_idx=None):
        self.model.eval()
        img_tensor = img_tensor.unsqueeze(0).to(DEVICE)
        logits = self.model(img_tensor)
        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()
        self.model.zero_grad()
        logits[0, class_idx].backward()

        weights = self.grads.mean(dim=(2, 3), keepdim=True)
        cam     = (weights * self.acts).sum(dim=1, keepdim=True)
        cam     = torch.relu(cam).squeeze().cpu().numpy()
        cam     = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))
        cam     = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, class_idx

    def remove(self):
        self.handle_f.remove()
        self.handle_b.remove()


class AttentionRollout:
    """Uses patch-token norms as a stand-in for attention maps."""

    def __init__(self, model):
        self.model = model
        self.hooks = []
        for block in model.blocks:
            h = block.attn.register_forward_hook(lambda *a: None)
            self.hooks.append(h)

    def generate(self, img_tensor):
        self.model.eval()
        img_tensor = img_tensor.unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            feats = self.model.forward_features(img_tensor)
            patch_tokens = feats[:, 1:]
            norm_map = patch_tokens.norm(dim=-1).squeeze(0)
            n_patches = int(norm_map.shape[0]**0.5)
            spatial = norm_map.reshape(n_patches, n_patches).cpu().numpy()
            spatial = cv2.resize(spatial, (IMG_SIZE, IMG_SIZE))
            spatial = (spatial - spatial.min()) / (spatial.max() - spatial.min() + 1e-8)

        return spatial

    def remove(self):
        for h in self.hooks:
            h.remove()


def overlay_heatmap(img_pil, cam, alpha=0.45, colormap=cv2.COLORMAP_JET):
    img_arr = np.array(img_pil.resize((IMG_SIZE, IMG_SIZE))).astype(np.uint8)
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), colormap)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(img_arr, 1 - alpha, heatmap, alpha, 0)
    return overlay


def main():
    print("=" * 60)
    print("Step 5: Grad-CAM & Attention Visualizations")
    print("=" * 60)

    # using ImageNet weights — we never saved fine-tuned checkpoints during CV
    print("\n  Building models...")
    efficientnet = timm.create_model("efficientnet_b0", pretrained=True,
                                     num_classes=NUM_CLASSES).to(DEVICE)
    vit          = timm.create_model("vit_base_patch16_224", pretrained=True,
                                     num_classes=NUM_CLASSES).to(DEVICE)

    target_layer = efficientnet.conv_head
    gradcam      = GradCAM(efficientnet, target_layer)

    n_cols = 3
    n_rows = len(TOMATO_CLASSES)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 4, n_rows * 3.2))

    for row, cls in enumerate(TOMATO_CLASSES):
        cls_dir = RAW_DIR / cls
        imgs    = sorted(cls_dir.glob("*.JPG")) + sorted(cls_dir.glob("*.jpg"))
        if not imgs:
            continue
        img_path = imgs[len(imgs)//2]
        img_pil  = Image.open(img_path).convert("RGB")
        img_t    = TRANSFORM(img_pil)

        cam, pred_idx = gradcam.generate(img_t)
        gcam_overlay  = overlay_heatmap(img_pil, cam)

        attn_rollout = AttentionRollout(vit)
        spatial      = attn_rollout.generate(img_t)
        attn_rollout.remove()
        vit_overlay  = overlay_heatmap(img_pil, spatial, colormap=cv2.COLORMAP_MAGMA)

        short_name = CLASS_NAMES[row]
        axes[row, 0].imshow(img_pil.resize((IMG_SIZE, IMG_SIZE)))
        axes[row, 0].set_title(f"{short_name[:22]}\n(original)", fontsize=7)
        axes[row, 1].imshow(gcam_overlay)
        axes[row, 1].set_title("Grad-CAM\n(EfficientNet)", fontsize=7)
        axes[row, 2].imshow(vit_overlay)
        axes[row, 2].set_title("Feature Map\n(ViT)", fontsize=7)

        for ax in axes[row]:
            ax.axis("off")

    plt.suptitle("Model Interpretability: Grad-CAM (CNN) vs Attention Proxy (ViT)",
                 fontsize=13, y=1.005)
    plt.tight_layout()
    out_path = OUT_DIR / "gradcam_all_classes.png"
    plt.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close()
    gradcam.remove()
    print(f"  → Saved: {out_path}")

    fig2, axes2 = plt.subplots(2, 5, figsize=(20, 8))
    for col, cls in enumerate(TOMATO_CLASSES[:5]):
        cls_dir = RAW_DIR / cls
        imgs    = sorted(cls_dir.glob("*.JPG"))
        img_pil = Image.open(imgs[0]).convert("RGB")
        img_t   = TRANSFORM(img_pil)
        cam, _  = gradcam.generate(img_t)
        gcam_ov = overlay_heatmap(img_pil, cam)
        axes2[0, col].imshow(img_pil.resize((IMG_SIZE, IMG_SIZE)))
        axes2[0, col].set_title(CLASS_NAMES[col][:18], fontsize=8)
        axes2[0, col].axis("off")
        axes2[1, col].imshow(gcam_ov)
        axes2[1, col].set_title("Grad-CAM", fontsize=8)
        axes2[1, col].axis("off")

    plt.suptitle("Grad-CAM: Does EfficientNet Focus on Disease Regions?", fontsize=12)
    plt.tight_layout()
    out2 = OUT_DIR / "gradcam_detail.png"
    plt.savefig(out2, dpi=120, bbox_inches="tight")
    plt.close()
    gradcam.remove()
    print(f"  → Saved: {out2}")
    print("Done.")


if __name__ == "__main__":
    main()
