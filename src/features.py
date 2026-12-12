"""Turn a folder of images into CNN embeddings with a pretrained torchvision model."""
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import get_model, get_model_weights
from torchvision.io import ImageReadMode, decode_image, read_file

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def list_images(folder):
    paths = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        raise SystemExit(f"No images found in {folder}")
    ids = [p.stem for p in paths]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"Duplicate image names in {folder}: file names are used as ids")
    return paths


def build_extractor(backbone):
    """Load a pretrained CNN and drop its classification layer.

    The last Linear layer maps features to ImageNet classes. Replacing it with
    Identity makes the model return the embedding that fed it (2048-d for resnet50).
    """
    weights = get_model_weights(backbone).DEFAULT
    model = get_model(backbone, weights=weights)
    linears = [name for name, m in model.named_modules() if isinstance(m, nn.Linear)]
    if not linears:
        raise SystemExit(f"{backbone} has no Linear classification layer to remove")
    parent, _, child = linears[-1].rpartition(".")
    setattr(model.get_submodule(parent), child, nn.Identity())
    return model.eval(), weights.transforms()


class ImageFolder(Dataset):
    def __init__(self, paths, transform):
        self.paths, self.transform = paths, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            image = decode_image(read_file(str(self.paths[i])), mode=ImageReadMode.RGB)
        except RuntimeError as err:  # the Kaggle download contains broken files
            print(f"Skipping unreadable image {self.paths[i]}: {str(err).splitlines()[0]}")
            return None
        return i, self.transform(image)


def _collate(batch):
    batch = [item for item in batch if item is not None]
    if not batch:
        return None
    rows, images = zip(*batch)
    return list(rows), torch.stack(images)


@torch.inference_mode()
def embed_folder(folder, backbone="resnet50", batch_size=128, workers=8, device=None):
    """Return (ids, embeddings) for every readable image in `folder`."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    paths = list_images(folder)
    model, transform = build_extractor(backbone)
    model.to(device)
    loader = DataLoader(ImageFolder(paths, transform), batch_size=batch_size,
                        num_workers=workers, collate_fn=_collate, pin_memory=device == "cuda")

    ids, chunks = [], []
    for n, batch in enumerate(loader, 1):
        if batch is not None:
            rows, images = batch
            with torch.autocast(device, enabled=device == "cuda"):
                features = model(images.to(device, non_blocking=True))
            chunks.append(features.float().cpu().numpy())
            ids += [paths[r].stem for r in rows]
        if n % 50 == 0 or n == len(loader):
            print(f"  embedded {len(ids)}/{len(paths)} images")
    if not ids:
        raise SystemExit(f"None of the images in {folder} could be read")
    return np.array(ids), np.concatenate(chunks)
