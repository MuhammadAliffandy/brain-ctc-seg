"""Deterministic, explicitly versioned augmentation for the A8-aligned rerun."""

import importlib.metadata

import cv2
import numpy as np


def a8_transform(image, mask, spec, training, seed):
    """Shared across models. Elastic is joint; CLAHE changes only the image."""
    rng = np.random.default_rng(seed)
    if training and spec["elastic_p"] > 0:
        if importlib.metadata.version("albumentations") != "2.0.8":
            raise RuntimeError("This registered augmentation requires albumentations==2.0.8")
        import albumentations as A
        elastic = A.Compose([A.ElasticTransform(alpha=spec["elastic_alpha"], sigma=spec["elastic_sigma"],
            interpolation=cv2.INTER_LINEAR, mask_interpolation=cv2.INTER_NEAREST,
            border_mode=cv2.BORDER_CONSTANT, fill=0, fill_mask=0, p=spec["elastic_p"])], seed=int(seed))
        transformed = elastic(image=image, mask=mask.astype(np.uint8))
        image, mask = transformed["image"], transformed["mask"]
    probability = spec["clahe_train_p"] if training else 1.
    if rng.random() < probability:
        clip = rng.uniform(*spec["clahe_train_clip"]) if training else spec["clahe_eval_clip"]
        clahe = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=tuple(spec["clahe_tiles"]))
        quantized = np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)
        image = np.stack([clahe.apply(quantized[..., channel]) for channel in range(image.shape[-1])], axis=-1).astype(np.float32) / 255.
    return np.ascontiguousarray(image, dtype=np.float32), mask.astype(np.int64)
