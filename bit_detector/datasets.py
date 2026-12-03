from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
import random
import warnings
from typing import Iterable, Literal, Sequence

import numpy as np
from PIL import Image, ImageFile, UnidentifiedImageError
import torch
from torch.utils.data import Dataset

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
MAX_IMAGE_LOAD_ATTEMPTS = 10
ORIGINAL_PATCH_SIZE = 48
ORIGINAL_PATCH_STRIDE = 48

# Large image datasets can contain otherwise decodable JPEGs missing a few trailing bytes.
ImageFile.LOAD_TRUNCATED_IMAGES = True


@dataclass(frozen=True)
class ImageRecord:
    path: str
    label: int
    dataset: str
    subset: str = ""
    generator: str = ""
    split: str = ""
    category: str = ""
    class_dir: str = ""


@dataclass(frozen=True)
class PatchRecord:
    image_index: int
    top: int
    left: int


def is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def iter_images(root: Path) -> Iterable[Path]:
    if not root.exists():
        return []
    return sorted(path for path in root.rglob("*") if is_image_file(path))


def scan_nature_training(root: str | Path) -> list[ImageRecord]:
    root_path = Path(root)
    records = [
        ImageRecord(path=str(path), label=0, dataset="genimage", subset="imagenet_ai_0419_sdv4", split="train", class_dir="nature")
        for path in iter_images(root_path)
    ]
    bad_paths = [record.path for record in records if "/ai/" in record.path.replace("\\", "/").lower()]
    if bad_paths:
        raise ValueError(f"training root unexpectedly contains ai paths, first one: {bad_paths[0]}")
    return records


def scan_real_training_roots(roots: Sequence[str | Path]) -> list[ImageRecord]:
    records: list[ImageRecord] = []
    for root in roots:
        root_path = Path(root)
        dataset_name = root_path.name.lower() or "real"
        if not root_path.exists():
            raise FileNotFoundError(f"training root does not exist: {root_path}")
        for image_path in iter_images(root_path):
            relative_parts = image_path.relative_to(root_path).parts
            subset = relative_parts[0] if len(relative_parts) > 1 else root_path.name
            records.append(
                ImageRecord(
                    path=str(image_path),
                    label=0,
                    dataset=dataset_name,
                    subset=subset,
                    split="train",
                    class_dir="real",
                )
            )
    return records


def scan_genimage(
    root: str | Path,
    exclude_substring: str = "midjourney",
    splits: Sequence[str] = ("val",),
) -> list[ImageRecord]:
    root_path = Path(root)
    records: list[ImageRecord] = []
    excluded = exclude_substring.lower() if exclude_substring else ""

    for subset_dir in sorted(path for path in root_path.iterdir() if path.is_dir()):
        subset = subset_dir.name
        if excluded and excluded in subset.lower():
            continue
        for split in splits:
            for class_dir, label in (("nature", 0), ("ai", 1)):
                image_dir = subset_dir / split / class_dir
                if not image_dir.exists():
                    continue
                for image_path in iter_images(image_dir):
                    records.append(
                        ImageRecord(
                            path=str(image_path),
                            label=label,
                            dataset="genimage",
                            subset=subset,
                            split=split,
                            class_dir=class_dir,
                        )
                    )
    return records


def scan_forensynths(root: str | Path) -> list[ImageRecord]:
    root_path = Path(root)
    records: list[ImageRecord] = []
    label_dirs = {"0_real": 0, "1_fake": 1}

    for class_path in sorted(path for path in root_path.rglob("*") if path.is_dir() and path.name in label_dirs):
        relative = class_path.relative_to(root_path).parts
        if not relative:
            continue
        if len(relative) == 1:
            generator = root_path.name
            category = ""
            class_dir = relative[0]
        else:
            generator = relative[0]
            category = "/".join(relative[1:-1])
            class_dir = relative[-1]
        label = label_dirs[class_dir]
        for image_path in iter_images(class_path):
            records.append(
                ImageRecord(
                    path=str(image_path),
                    label=label,
                    dataset="forensynths",
                    generator=generator,
                    category=category,
                    class_dir=class_dir,
                )
            )
    return records


def augment_like_original(array: np.ndarray, mode: int) -> np.ndarray:
    if mode == 0:
        output = array
    elif mode == 1:
        output = np.flipud(array)
    elif mode == 2:
        output = np.rot90(array)
    elif mode == 3:
        output = np.flipud(np.rot90(array))
    elif mode == 4:
        output = np.rot90(array, k=2)
    elif mode == 5:
        output = np.flipud(np.rot90(array, k=2))
    elif mode == 6:
        output = np.rot90(array, k=3)
    elif mode == 7:
        output = np.flipud(np.rot90(array, k=3))
    else:
        raise ValueError(f"unknown augmentation mode: {mode}")
    return np.ascontiguousarray(output)


class BitResidualDataset(Dataset):
    def __init__(
        self,
        records: list[ImageRecord],
        image_size: int = ORIGINAL_PATCH_SIZE,
        mode: Literal["train", "val", "eval"] = "eval",
        image_cache_size: int = 32,
        cache_images: bool = False,
        cache_patches: bool = False,
        patches_per_image: int | None = None,
    ) -> None:
        self.records = records
        self.image_size = image_size
        self.mode = mode
        self.image_cache_size = image_cache_size
        self.cache_images = cache_images
        self.patches_per_image = patches_per_image if mode in {"train", "val"} else None
        self.valid_image_indices = self._build_valid_image_indices() if mode in {"train", "val"} and self.patches_per_image else []
        self._reported_bad_images: set[str] = set()
        self.cache_patches = cache_patches and mode in {"train", "val"} and not self.patches_per_image
        self.patch_records = self._build_patch_records() if mode in {"train", "val"} and not self.patches_per_image else []
        self._preloaded_images = self._preload_images() if cache_images else {}
        self._image_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._patch_cache = self._preload_patches() if self.cache_patches else None
        if self._patch_cache is not None:
            self._preloaded_images = {}
            self._image_cache.clear()

    def __len__(self) -> int:
        if self.mode in {"train", "val"} and self.patches_per_image:
            return len(self.valid_image_indices) * self.patches_per_image
        return len(self.patch_records) if self.mode in {"train", "val"} else len(self.records)

    def __getitem__(self, index: int) -> dict[str, object]:
        if self.mode == "eval":
            try:
                return self._get_item(index)
            except (OSError, UnidentifiedImageError) as exc:
                path = self._image_path_for_item(index)
                raise OSError(f"failed to decode image: {path}") from exc

        item_count = len(self)
        if item_count == 0:
            raise IndexError("cannot load an item from an empty dataset")

        attempts = min(MAX_IMAGE_LOAD_ATTEMPTS, item_count)
        candidate_index = index
        last_error: OSError | None = None
        last_path = ""
        for attempt in range(attempts):
            try:
                return self._get_item(candidate_index)
            except (OSError, UnidentifiedImageError) as exc:
                last_error = exc
                last_path = self._image_path_for_item(candidate_index)
                if last_path not in self._reported_bad_images:
                    self._reported_bad_images.add(last_path)
                    warnings.warn(
                        f"skipping unreadable image {last_path}: {exc}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                if self.mode == "train" and item_count > 1:
                    candidate_index = random.randrange(item_count - 1)
                    if candidate_index >= index:
                        candidate_index += 1
                else:
                    candidate_index = (index + attempt + 1) % item_count

        raise OSError(f"failed to load an image after {attempts} attempts; last path: {last_path}") from last_error

    def _get_item(self, index: int) -> dict[str, object]:
        if self.mode in {"train", "val"} and self.patches_per_image:
            image_index = self.valid_image_indices[index // self.patches_per_image]
            crop_index = index % self.patches_per_image
            record = self.records[image_index]
            if self.mode == "train":
                image = self._load_random_patch(Path(record.path), augment=True)
            else:
                image = self._load_fixed_patch(Path(record.path), crop_index, self.patches_per_image)
        elif self.mode in {"train", "val"}:
            patch_record = self.patch_records[index]
            record = self.records[patch_record.image_index]
            image = self._load_patch(index, Path(record.path), patch_record, augment=self.mode == "train")
        else:
            record = self.records[index]
            image = self._load_eval_image(Path(record.path))
        return {
            "image": image,
            "label": torch.tensor(record.label, dtype=torch.long),
            "path": record.path,
            "dataset": record.dataset,
            "subset": record.subset,
            "generator": record.generator,
            "split": record.split,
            "category": record.category,
            "class_dir": record.class_dir,
        }

    def _image_path_for_item(self, index: int) -> str:
        if self.mode in {"train", "val"} and self.patches_per_image:
            image_index = self.valid_image_indices[index // self.patches_per_image]
        elif self.mode in {"train", "val"}:
            image_index = self.patch_records[index].image_index
        else:
            image_index = index
        return self.records[image_index].path

    def _read_image_size(self, path: str) -> tuple[int, int] | None:
        try:
            with Image.open(path) as image:
                return image.size
        except (OSError, UnidentifiedImageError):
            return None

    def _build_valid_image_indices(self) -> list[int]:
        patch_size = self.image_size
        valid_indices: list[int] = []
        for image_index, record in enumerate(self.records):
            size = self._read_image_size(record.path)
            if size is None:
                continue
            width, height = size
            if width >= patch_size and height >= patch_size:
                valid_indices.append(image_index)
        return valid_indices

    def _build_patch_records(self) -> list[PatchRecord]:
        patch_size = self.image_size
        patch_records: list[PatchRecord] = []
        for image_index, record in enumerate(self.records):
            size = self._read_image_size(record.path)
            if size is None:
                continue
            width, height = size
            if width < patch_size or height < patch_size:
                continue
            for top in range(0, height - patch_size + 1, ORIGINAL_PATCH_STRIDE):
                for left in range(0, width - patch_size + 1, ORIGINAL_PATCH_STRIDE):
                    patch_records.append(PatchRecord(image_index=image_index, top=top, left=left))
        return patch_records

    def _preload_images(self) -> dict[str, np.ndarray]:
        return {record.path: self._read_image_array(Path(record.path)) for record in self.records}

    def _preload_patches(self) -> np.ndarray:
        patches = np.empty((len(self.patch_records), self.image_size, self.image_size, 3), dtype=np.uint8)
        loaded_images: dict[int, np.ndarray] = {}
        for patch_index, patch_record in enumerate(self.patch_records):
            image = loaded_images.get(patch_record.image_index)
            if image is None:
                image = self._read_image_array(Path(self.records[patch_record.image_index].path))
                loaded_images = {patch_record.image_index: image}
            top = patch_record.top
            left = patch_record.left
            patches[patch_index] = image[top:top + self.image_size, left:left + self.image_size]
        return patches

    def _read_image_array(self, path: Path) -> np.ndarray:
        with Image.open(path) as image:
            return np.array(image.convert("RGB"), dtype=np.uint8)

    def _load_image_array(self, path: Path) -> np.ndarray:
        cache_key = str(path)
        if cache_key in self._preloaded_images:
            return self._preloaded_images[cache_key]
        if self.image_cache_size <= 0:
            return self._read_image_array(path)
        cached = self._image_cache.get(cache_key)
        if cached is not None:
            self._image_cache.move_to_end(cache_key)
            return cached
        array = self._read_image_array(path)
        self._image_cache[cache_key] = array
        if len(self._image_cache) > self.image_cache_size:
            self._image_cache.popitem(last=False)
        return array

    def _load_patch(self, index: int, path: Path, patch_record: PatchRecord, augment: bool) -> torch.Tensor:
        if self._patch_cache is not None:
            patch = self._patch_cache[index]
        else:
            patch_size = self.image_size
            array = self._load_image_array(path)
            left = patch_record.left
            top = patch_record.top
            patch = array[top:top + patch_size, left:left + patch_size]
        return self._patch_to_tensor(patch, augment=augment)

    def _load_random_patch(self, path: Path, augment: bool) -> torch.Tensor:
        patch_size = self.image_size
        array = self._load_image_array(path)
        height, width = array.shape[:2]
        top = random.randint(0, height - patch_size)
        left = random.randint(0, width - patch_size)
        patch = array[top:top + patch_size, left:left + patch_size]
        return self._patch_to_tensor(patch, augment=augment)

    def _load_fixed_patch(self, path: Path, crop_index: int, crop_count: int) -> torch.Tensor:
        patch_size = self.image_size
        array = self._load_image_array(path)
        height, width = array.shape[:2]
        if crop_count <= 1:
            top = (height - patch_size) // 2
            left = (width - patch_size) // 2
        else:
            cols = int(np.ceil(np.sqrt(crop_count)))
            rows = int(np.ceil(crop_count / cols))
            row = crop_index // cols
            col = crop_index % cols
            top = round(row * (height - patch_size) / max(rows - 1, 1))
            left = round(col * (width - patch_size) / max(cols - 1, 1))
        patch = array[top:top + patch_size, left:left + patch_size]
        return self._patch_to_tensor(patch, augment=False)

    def _patch_to_tensor(self, patch: np.ndarray, augment: bool) -> torch.Tensor:
        if augment:
            patch = augment_like_original(patch, random.randint(0, 7))
        patch = patch.astype(np.float32) / 255.0
        return torch.from_numpy(np.ascontiguousarray(patch)).permute(2, 0, 1).contiguous()

    def _load_eval_image(self, path: Path) -> torch.Tensor:
        array = self._load_image_array(path)
        if self.image_size > 0:
            image = Image.fromarray(array)
            image = self._resize_and_center_crop(image)
            array = np.array(image, dtype=np.float32)
        return torch.from_numpy(np.ascontiguousarray(array / 255.0)).permute(2, 0, 1).contiguous()

    def _resize_and_center_crop(self, image: Image.Image) -> Image.Image:
        width, height = image.size
        target = self.image_size
        if width < target or height < target:
            scale = target / float(min(width, height))
            new_size = (max(target, round(width * scale)), max(target, round(height * scale)))
            image = image.resize(new_size, Image.BICUBIC)
            width, height = image.size

        if width == target and height == target:
            return image

        left = (width - target) // 2
        top = (height - target) // 2
        return image.crop((left, top, left + target, top + target))


def summarize_records(records: list[ImageRecord]) -> dict[str, int]:
    summary: dict[str, int] = {"total": len(records), "real": 0, "fake": 0}
    for record in records:
        summary["real" if record.label == 0 else "fake"] += 1
        key_parts = [record.dataset]
        if record.subset:
            key_parts.append(record.subset)
        if record.generator:
            key_parts.append(record.generator)
        if record.split:
            key_parts.append(record.split)
        if record.class_dir:
            key_parts.append(record.class_dir)
        key = "/".join(key_parts)
        summary[key] = summary.get(key, 0) + 1
    return summary
