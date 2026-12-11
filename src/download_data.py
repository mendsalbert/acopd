"""Download PlantVillage tomato leaf images from GitHub (150 per class)."""
import json
import urllib.request
import urllib.parse
import concurrent.futures
import time
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data" / "raw"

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

GITHUB_API = "https://api.github.com/repos/spMohanty/PlantVillage-Dataset/contents/raw/color/{class_name}"
IMAGES_PER_CLASS = 150


def get_file_list(class_name):
    url = GITHUB_API.format(class_name=urllib.parse.quote(class_name))
    headers = {"User-Agent": "PlantVillage-Downloader/1.0"}
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read())


def download_image(item, dest_dir):
    fname = item["name"]
    dest_path = dest_dir / fname
    if dest_path.exists():
        return True
    try:
        urllib.request.urlretrieve(item["download_url"], dest_path)
        return True
    except Exception as e:
        print(f"  ✗ Failed {fname}: {e}")
        return False


def download_class(class_name, n=IMAGES_PER_CLASS):
    dest_dir = DATA_DIR / class_name
    dest_dir.mkdir(parents=True, exist_ok=True)

    existing = list(dest_dir.glob("*.JPG")) + list(dest_dir.glob("*.jpg")) + \
               list(dest_dir.glob("*.png")) + list(dest_dir.glob("*.PNG"))
    if len(existing) >= n:
        print(f"  ✓ {class_name}: already has {len(existing)} images, skipping")
        return len(existing)

    print(f"  → Fetching file list for {class_name}...")
    files = get_file_list(class_name)
    files = [f for f in files if f["type"] == "file"][:n]

    downloaded = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as executor:
        futures = {executor.submit(download_image, f, dest_dir): f for f in files}
        for future in concurrent.futures.as_completed(futures):
            if future.result():
                downloaded += 1

    print(f"  ✓ {class_name}: {downloaded}/{n} images")
    return downloaded


def main():
    print("=" * 60)
    print("PlantVillage Tomato Dataset Downloader")
    print("=" * 60)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    total = 0
    for cls in TOMATO_CLASSES:
        try:
            count = download_class(cls)
            total += count
            time.sleep(0.5)  # don't hammer the API
        except Exception as e:
            print(f"  ✗ Error downloading {cls}: {e}")

    print(f"\nTotal images downloaded: {total}")
    print(f"Data directory: {DATA_DIR}")

    print("\nClass distribution:")
    for cls in TOMATO_CLASSES:
        cls_dir = DATA_DIR / cls
        if cls_dir.exists():
            imgs = list(cls_dir.glob("*.JPG")) + list(cls_dir.glob("*.jpg")) + \
                   list(cls_dir.glob("*.png")) + list(cls_dir.glob("*.PNG"))
            print(f"  {cls}: {len(imgs)} images")


if __name__ == "__main__":
    main()
