"""Proposal: preprocessing that targets the perturbations named in the assignment.

The assignment evaluates robustness to colour/brightness shift, JPEG
compression, Gaussian blur and Gaussian noise. Two stages are proposed for the
two perturbations that classical colour descriptors cannot ignore:

``denoise``
    ``median`` or ``gaussian`` filtering suppresses additive noise.
``color``
    Reinhard normalisation maps every tile to the colour statistics of the
    training set in CIELAB, removing global colour/brightness/contrast drift.
``clahe``
    local contrast equalisation on the L channel, optional ablation axis.

The reference statistics are fitted **on the training split only** and stored in
the model artifact, so validation and robustness inference reuse exactly the
same transformation (no leakage, no drift between runs). Hyperparameters are
fixed beforehand and are not tuned on ``robustness.csv``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

import cv2
import numpy as np
from skimage.color import lab2rgb, rgb2lab

COLOR_OPTIONS = ("none", "reinhard")
DENOISE_OPTIONS = ("none", "median", "gaussian")


@dataclass
class Preprocessor:
    """Composable, serialisable preprocessing stage."""

    color: str = "none"
    denoise: str = "none"
    denoise_kernel: int = 3
    clahe: bool = False
    clahe_clip: float = 2.0
    clahe_grid: int = 8
    mean: np.ndarray | None = None
    std: np.ndarray | None = None

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "Preprocessor":
        settings = dict(config.get("preprocess", {}) or {})
        color = str(settings.get("color", "none")).strip().lower()
        denoise = str(settings.get("denoise", "none")).strip().lower()
        if color not in COLOR_OPTIONS:
            raise ValueError(f"preprocess.color must be one of {COLOR_OPTIONS}, got {color!r}")
        if denoise not in DENOISE_OPTIONS:
            raise ValueError(
                f"preprocess.denoise must be one of {DENOISE_OPTIONS}, got {denoise!r}"
            )
        return cls(
            color=color,
            denoise=denoise,
            denoise_kernel=int(settings.get("denoise_kernel", 3)),
            clahe=bool(settings.get("clahe", False)),
            clahe_clip=float(settings.get("clahe_clip", 2.0)),
            clahe_grid=int(settings.get("clahe_grid", 8)),
        )

    # ------------------------------------------------------------------ #
    @property
    def enabled(self) -> bool:
        return self.color != "none" or self.denoise != "none" or self.clahe

    def fit(self, images: Iterable[np.ndarray], max_images: int = 400) -> "Preprocessor":
        """Estimate the Reinhard reference from training images."""
        if self.color != "reinhard":
            return self
        means: list[np.ndarray] = []
        stds: list[np.ndarray] = []
        for index, image in enumerate(images):
            if index >= max_images:
                break
            flat = _to_lab(image).reshape(-1, 3)
            means.append(flat.mean(axis=0))
            stds.append(flat.std(axis=0))
        if not means:
            raise ValueError("cannot fit the colour reference without images")
        # Average of the per-image statistics (as in Reinhard et al.), so the target
        # std is comparable with the per-image std used in transform().
        self.mean = np.mean(means, axis=0).astype(np.float32)
        self.std = np.mean(stds, axis=0).astype(np.float32) + 1e-6
        return self

    def transform(self, image: np.ndarray) -> np.ndarray:
        result = image
        if self.denoise == "median":
            result = _median(result, self.denoise_kernel)
        elif self.denoise == "gaussian":
            result = _gaussian(result, self.denoise_kernel)
        if self.color == "reinhard":
            result = self._reinhard(result)
        if self.clahe:
            result = _clahe(result, self.clahe_clip, self.clahe_grid)
        return np.ascontiguousarray(result, dtype=np.uint8)

    def __call__(self, image: np.ndarray) -> np.ndarray:
        return self.transform(image)

    def _reinhard(self, image: np.ndarray) -> np.ndarray:
        if self.mean is None or self.std is None:
            raise RuntimeError(
                "Reinhard normalisation needs reference statistics; call fit() first"
            )
        lab = _to_lab(image)
        flat = lab.reshape(-1, 3)
        current_mean = flat.mean(axis=0)
        current_std = flat.std(axis=0) + 1e-6
        normalised = (flat - current_mean) / current_std * self.std + self.mean
        return _from_lab(normalised.reshape(lab.shape))

    def describe(self) -> dict[str, Any]:
        return {
            "color": self.color,
            "denoise": self.denoise,
            "denoise_kernel": self.denoise_kernel,
            "clahe": self.clahe,
            "clahe_clip": self.clahe_clip,
            "reference_mean": None if self.mean is None else self.mean.tolist(),
            "reference_std": None if self.std is None else self.std.tolist(),
        }


def _to_lab(image: np.ndarray) -> np.ndarray:
    return rgb2lab(image.astype(np.float32) / 255.0).astype(np.float32)


def _from_lab(lab: np.ndarray) -> np.ndarray:
    rgb = lab2rgb(lab)
    return np.rint(np.clip(rgb * 255.0, 0, 255)).astype(np.uint8)


def _odd(kernel: int) -> int:
    kernel = max(1, int(kernel))
    return kernel if kernel % 2 == 1 else kernel + 1


def _median(image: np.ndarray, kernel: int) -> np.ndarray:
    return cv2.medianBlur(image, _odd(kernel))


def _gaussian(image: np.ndarray, kernel: int) -> np.ndarray:
    size = _odd(kernel)
    return cv2.GaussianBlur(image, (size, size), 0)


def _clahe(image: np.ndarray, clip: float, grid: int) -> np.ndarray:
    lab = _to_lab(image)
    lightness = lab[..., 0]
    low, high = float(lightness.min()), float(lightness.max())
    if high - low < 1e-6:
        return image
    scaled = ((lightness - low) / (high - low) * 255.0).astype(np.uint8)
    equaliser = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid))
    enhanced = equaliser.apply(scaled).astype(np.float32) / 255.0 * (high - low) + low
    lab[..., 0] = enhanced
    return _from_lab(lab)
