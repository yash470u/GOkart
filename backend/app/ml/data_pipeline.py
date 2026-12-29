"""Module 1: Dataset ingestion, preprocessing, and class-incremental stage splitting."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import v2


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Process-wide RAM cache of decoded resized uint8 RGB tensors: (path, side_px) -> uint8[3, H, W]
_UINT8_CACHE: dict[tuple[str, int], torch.Tensor] = {}
_MAX_CACHE_ITEMS = 12000


@dataclass(frozen=True)
class SampleRecord:
    """Single image sample bound to a canonical SKU class name."""

    path: str
    class_name: str
    class_idx: int


@dataclass
class StageSplit:
    """Train, stage-only validation, and stage-specific test records for stage t."""

    stage_idx: int
    class_names: list[str]
    class_to_idx: dict[str, int]
    train_records: list[SampleRecord]
    val_records: list[SampleRecord]
    test_records: list[SampleRecord]


@dataclass
class IncrementalDatasetManifest:
    """Reproducible manifest describing dataset metadata and all CIL stage splits."""

    dataset_name: str
    version: str
    license_name: str
    input_format: str
    root_dir: str
    image_size: int
    seed: int
    num_classes: int
    total_images: int
    class_order: list[str]
    class_to_idx: dict[str, int]
    stages: list[StageSplit]

    def to_dict(self) -> dict:
        return {
            "dataset_name": self.dataset_name,
            "version": self.version,
            "license_name": self.license_name,
            "input_format": self.input_format,
            "root_dir": self.root_dir,
            "image_size": self.image_size,
            "seed": self.seed,
            "num_classes": self.num_classes,
            "total_images": self.total_images,
            "class_order": self.class_order,
            "class_to_idx": self.class_to_idx,
            "stages": [
                {
                    "stage_idx": s.stage_idx,
                    "class_names": s.class_names,
                    "class_to_idx": s.class_to_idx,
                    "train_records": [asdict(r) for r in s.train_records],
                    "val_records": [asdict(r) for r in s.val_records],
                    "test_records": [asdict(r) for r in s.test_records],
                }
                for s in self.stages
            ],
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> IncrementalDatasetManifest:
        raw = json.loads(path.read_text(encoding="utf-8"))
        stages = [
            StageSplit(
                stage_idx=s["stage_idx"],
                class_names=s["class_names"],
                class_to_idx=s["class_to_idx"],
                train_records=[SampleRecord(**r) for r in s["train_records"]],
                val_records=[SampleRecord(**r) for r in s["val_records"]],
                test_records=[SampleRecord(**r) for r in s["test_records"]],
            )
            for s in raw["stages"]
        ]
        return cls(
            dataset_name=raw["dataset_name"],
            version=raw["version"],
            license_name=raw["license_name"],
            input_format=raw["input_format"],
            root_dir=raw["root_dir"],
            image_size=raw["image_size"],
            seed=raw["seed"],
            num_classes=raw["num_classes"],
            total_images=raw["total_images"],
            class_order=raw["class_order"],
            class_to_idx=raw["class_to_idx"],
            stages=stages,
        )


def build_transforms(image_size: int = 224) -> tuple[transforms.Compose, transforms.Compose]:
    """Build identical preprocessing transforms used across every CIL method."""
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return train_tf, eval_tf


def build_gpu_train_augment(image_size: int = 224) -> v2.Compose:
    """Batched GPU/tensor equivalent of train_tf for fast training without CPU bottlenecks."""
    return v2.Compose(
        [
            v2.RandomResizedCrop(image_size, scale=(0.8, 1.0), antialias=True),
            v2.RandomHorizontalFlip(p=0.5),
            v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=list(IMAGENET_MEAN), std=list(IMAGENET_STD)),
        ]
    )


def _load_cached_uint8(path: str, side_px: int) -> torch.Tensor:
    key = (path, side_px)
    cached = _UINT8_CACHE.get(key)
    if cached is not None:
        return cached
    with Image.open(path) as img:
        rgb = img.convert("RGB").resize((side_px, side_px), Image.BILINEAR)
    tensor = v2.functional.pil_to_tensor(rgb)  # uint8 [3, H, W]
    if len(_UINT8_CACHE) < _MAX_CACHE_ITEMS:
        _UINT8_CACHE[key] = tensor
    return tensor


class CachedTensorDataset(Dataset):
    """RAM-cached uint8 tensor dataset for high-throughput multi-run CIL experiments."""

    def __init__(
        self,
        records: Sequence[SampleRecord],
        side_px: int,
        normalize_output: bool = False,
    ) -> None:
        self.records = list(records)
        self.side_px = side_px
        self.normalize_output = normalize_output
        self._norm = v2.Compose(
            [
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(mean=list(IMAGENET_MEAN), std=list(IMAGENET_STD)),
            ]
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        rec = self.records[idx]
        t = _load_cached_uint8(rec.path, self.side_px)
        if self.normalize_output:
            t = self._norm(t)
        return t, rec.class_idx


class GroceryImageDataset(Dataset):
    """PyTorch Dataset backed by SampleRecord entries."""

    def __init__(self, records: Sequence[SampleRecord], transform: transforms.Compose) -> None:
        self.records = list(records)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        rec = self.records[idx]
        with Image.open(rec.path) as img:
            rgb = img.convert("RGB")
        return self.transform(rgb), rec.class_idx


def _scan_image_folder(root_dir: Path) -> dict[str, list[Path]]:
    """Scan a class-per-subdirectory dataset layout."""
    class_files: dict[str, list[Path]] = {}
    for subdir in sorted(p for p in root_dir.iterdir() if p.is_dir()):
        files = sorted(
            f for f in subdir.rglob("*") if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
        )
        if files:
            class_files[subdir.name] = files
    return class_files


def _scan_klasson_split_files(root_dir: Path) -> tuple[dict[str, dict[str, list[Path]]], dict]:
    """Scan Marcus Klasson GroceryStoreDataset when official train/val/test txt files exist."""
    dataset_root = root_dir / "dataset" if (root_dir / "dataset").exists() else root_dir
    train_txt = dataset_root / "train.txt"
    val_txt = dataset_root / "val.txt"
    test_txt = dataset_root / "test.txt"
    classes_csv = dataset_root / "classes.csv"
    if not (train_txt.exists() and val_txt.exists() and test_txt.exists()):
        return {}, {}

    fine_id_to_name: dict[str, str] = {}
    if classes_csv.exists():
        lines = classes_csv.read_text(encoding="utf-8").splitlines()
        for line in lines[1:]:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2:
                fine_name, fine_id = parts[0], parts[1]
                fine_id_to_name[fine_id] = fine_name

    per_class: dict[str, dict[str, list[Path]]] = {}
    for split_name, txt_path in (("train", train_txt), ("val", val_txt), ("test", test_txt)):
        for line in txt_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            rel_img = parts[0].lstrip("/")
            fine_id = parts[1] if len(parts) > 1 else Path(rel_img).parent.name
            class_name = fine_id_to_name.get(fine_id, Path(rel_img).parent.name)
            img_path = dataset_root / rel_img
            if not img_path.exists():
                continue
            bucket = per_class.setdefault(class_name, {"train": [], "val": [], "test": []})
            bucket[split_name].append(img_path)
    return per_class, {"used_official_splits": True}


def compute_stage_partition(
    class_order: list[str],
    initial_classes: int | None = None,
    classes_per_stage: int | None = None,
    num_stages: int | None = None,
) -> list[list[str]]:
    """Partition ordered classes into disjoint CIL stage subsets C_1..C_T."""
    n = len(class_order)
    if n == 0:
        raise ValueError("Cannot partition an empty class list.")

    if initial_classes is not None and classes_per_stage is not None:
        if initial_classes <= 0 or classes_per_stage <= 0:
            raise ValueError("initial_classes and classes_per_stage must be positive.")
        if initial_classes > n:
            raise ValueError(f"initial_classes ({initial_classes}) exceeds total classes ({n}).")
        stages = [class_order[:initial_classes]]
        idx = initial_classes
        while idx < n:
            stages.append(class_order[idx : idx + classes_per_stage])
            idx += classes_per_stage
        return stages

    t_count = num_stages or min(5, n)
    if t_count <= 0 or t_count > n:
        raise ValueError(f"Invalid num_stages={t_count} for {n} classes.")
    base, rem = divmod(n, t_count)
    stages = []
    idx = 0
    for s in range(t_count):
        size = base + (1 if s < rem else 0)
        stages.append(class_order[idx : idx + size])
        idx += size
    return stages


def build_incremental_manifest(
    root_dir: Path,
    dataset_name: str,
    version: str = "1.0",
    license_name: str = "unspecified",
    input_format: str = "isolated product images",
    image_size: int = 224,
    seed: int = 42,
    initial_classes: int | None = None,
    classes_per_stage: int | None = None,
    num_stages: int | None = None,
    max_classes: int | None = None,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    explicit_stage_classes: list[list[str]] | None = None,
) -> IncrementalDatasetManifest:
    """Create a deterministic CIL manifest with disjoint classes and stage-only validation."""
    rng = random.Random(seed)
    official_splits, _ = _scan_klasson_split_files(root_dir)

    if official_splits:
        all_class_names = sorted(official_splits.keys())
        total_images = sum(
            len(v["train"]) + len(v["val"]) + len(v["test"]) for v in official_splits.values()
        )
    else:
        folder_map = _scan_image_folder(root_dir)
        all_class_names = sorted(folder_map.keys())
        total_images = sum(len(v) for v in folder_map.values())

    if not all_class_names:
        raise FileNotFoundError(f"No class image directories found under {root_dir}")

    if explicit_stage_classes is not None:
        class_order = [c for stage in explicit_stage_classes for c in stage]
        if len(set(class_order)) != len(class_order):
            raise ValueError("Stage class sets must be mutually disjoint (C_s intersect C_t = empty).")
        stage_groups = explicit_stage_classes
    else:
        class_order = list(all_class_names)
        rng.shuffle(class_order)
        if max_classes is not None and max_classes < len(class_order):
            class_order = class_order[:max_classes]
        stage_groups = compute_stage_partition(
            class_order,
            initial_classes=initial_classes,
            classes_per_stage=classes_per_stage,
            num_stages=num_stages,
        )

    class_to_idx = {name: idx for idx, name in enumerate(class_order)}
    stages: list[StageSplit] = []

    for stage_idx, stage_classes in enumerate(stage_groups, start=1):
        train_recs: list[SampleRecord] = []
        val_recs: list[SampleRecord] = []
        test_recs: list[SampleRecord] = []

        for cname in stage_classes:
            cidx = class_to_idx[cname]
            if official_splits:
                splits_dict = official_splits[cname]
                tr_files = splits_dict["train"]
                va_files = splits_dict["val"]
                te_files = splits_dict["test"]
                if not va_files and len(tr_files) >= 5:
                    n_val = max(1, int(round(len(tr_files) * 0.15)))
                    tr_copy = list(tr_files)
                    rng.shuffle(tr_copy)
                    va_files, tr_files = tr_copy[:n_val], tr_copy[n_val:]
            else:
                files = list(folder_map[cname])
                rng.shuffle(files)
                n_total = len(files)
                if n_total < 3:
                    raise ValueError(
                        f"Class '{cname}' has only {n_total} images; need at least 3 for train/val/test."
                    )
                n_test = max(1, int(round(n_total * test_ratio)))
                n_val = max(1, int(round(n_total * val_ratio)))
                if n_test + n_val >= n_total:
                    n_test = 1
                    n_val = 1
                te_files = files[:n_test]
                va_files = files[n_test : n_test + n_val]
                tr_files = files[n_test + n_val :]

            train_recs.extend(SampleRecord(str(p), cname, cidx) for p in tr_files)
            val_recs.extend(SampleRecord(str(p), cname, cidx) for p in va_files)
            test_recs.extend(SampleRecord(str(p), cname, cidx) for p in te_files)

        stages.append(
            StageSplit(
                stage_idx=stage_idx,
                class_names=list(stage_classes),
                class_to_idx={cname: class_to_idx[cname] for cname in stage_classes},
                train_records=train_recs,
                val_records=val_recs,
                test_records=test_recs,
            )
        )

    return IncrementalDatasetManifest(
        dataset_name=dataset_name,
        version=version,
        license_name=license_name,
        input_format=input_format,
        root_dir=str(root_dir),
        image_size=image_size,
        seed=seed,
        num_classes=len(class_order),
        total_images=total_images,
        class_order=class_order,
        class_to_idx=class_to_idx,
        stages=stages,
    )
