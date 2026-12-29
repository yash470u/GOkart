"""Download and prepare grocery datasets (Freiburg Groceries, GroceryStoreDataset, Products-6K)."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile


ROOT_DIR = Path(__file__).resolve().parents[1]
DATASETS_DIR = ROOT_DIR / "storage" / "datasets"


def download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] already exists: {dest}")
        return dest
    print(f"[download] {url} -> {dest}")
    req = urllib.request.Request(url, headers={"User-Agent": "GOkart-Dataset-Fetcher/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as fh:
        shutil.copyfileobj(resp, fh)
    return dest


def prepare_grocery_store(target_dir: Path) -> Path:
    """Clone Marcus Klasson's GroceryStoreDataset (81 fine-grained SKU/product classes)."""
    repo_dir = target_dir / "grocery_store"
    if (repo_dir / "dataset" / "train.txt").exists():
        print(f"[ok] GroceryStoreDataset ready at {repo_dir}")
        return repo_dir
    if repo_dir.exists():
        shutil.rmtree(repo_dir)
    print(f"[git clone] marcusklasson/GroceryStoreDataset -> {repo_dir}")
    subprocess.run(
        ["git", "clone", "--depth", "1", "https://github.com/marcusklasson/GroceryStoreDataset.git", str(repo_dir)],
        check=True,
    )
    return repo_dir


def prepare_freiburg(target_dir: Path) -> Path:
    """Download and extract Freiburg Groceries Dataset (~5,000 images, 25 classes)."""
    out_dir = target_dir / "freiburg_groceries"
    images_dir = out_dir / "images"
    if images_dir.exists() and any(images_dir.iterdir()):
        print(f"[ok] Freiburg Groceries ready at {images_dir}")
        return images_dir

    out_dir.mkdir(parents=True, exist_ok=True)
    archive = out_dir / "freiburg_groceries_dataset.tar.gz"
    urls = [
        "http://aisdatasets.informatik.uni-freiburg.de/freiburg_groceries_dataset/freiburg_groceries_dataset.tar.gz",
        "https://huggingface.co/datasets/siddharth0697/freiburg_groceries/resolve/main/freiburg_groceries_dataset.tar.gz",
    ]
    downloaded = False
    for url in urls:
        try:
            download_file(url, archive)
            downloaded = True
            break
        except Exception as exc:
            print(f"[warn] failed mirror {url}: {exc}")
            if archive.exists():
                archive.unlink()
    if not downloaded:
        raise RuntimeError("Could not download Freiburg Groceries from primary mirrors.")

    print(f"[extract] {archive} -> {out_dir}")
    with tarfile.open(archive, "r:gz") as tf:
        tf.extractall(out_dir)

    if not images_dir.exists():
        # Handle nested layout
        for sub in out_dir.rglob("images"):
            if sub.is_dir():
                return sub
    return images_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare grocery datasets for GOkart.")
    parser.add_argument(
        "--dataset",
        choices=["grocery_store", "freiburg", "all"],
        default="grocery_store",
    )
    args = parser.parse_args()
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)

    if args.dataset in ("grocery_store", "all"):
        prepare_grocery_store(DATASETS_DIR)
    if args.dataset in ("freiburg", "all"):
        prepare_freiburg(DATASETS_DIR)


if __name__ == "__main__":
    main()
