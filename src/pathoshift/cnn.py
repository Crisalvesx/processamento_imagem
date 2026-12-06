"""Lightweight CNN in TensorFlow, meant to be trained on a GPU.

This module is a *reference implementation* kept in the repository so the
comparison in the report can be reproduced. It is not run by the automated
tests: training needs TensorFlow, a GPU for a reasonable wall-clock time, and
takes a few minutes per epoch.

Design choices, and why:

* **MobileNetV3-Small** (ImageNet weights, declared in the report): 2.5 M
  parameters, ~0.06 s/image on 4 CPU cores, so inference over 2,250 tiles stays
  far below the 10-minute budget even without a GPU.
* **Two stages**: train the head with a frozen backbone, then fine-tune the last
  blocks with a 20x smaller learning rate.
* **Validation macro F1** is the selection metric (classes are balanced, but the
  rubric asks for macro metrics everywhere).
* The same :class:`pathoshift.preprocess.Preprocessor` used by the classical
  baseline is applied here, so ``configs/cnn.yaml`` can reproduce the proposal
  comparison. Its reference statistics are fitted on the training split only
  and stored next to the weights.
* Augmentation is geometric plus a mild brightness jitter; no colour jitter,
  because the proposal is precisely about colour normalisation.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from . import LABELS, __version__
from .manifests import read_manifest, read_robustness, write_predictions
from .preprocess import Preprocessor

LABEL_TO_INDEX = {label: index for index, label in enumerate(LABELS)}


@dataclass
class TrainingResult:
    output_dir: Path
    history: dict[str, list[float]]
    best_val_macro_f1: float
    train_seconds: float
    device: str


def _configure_device(device: str):
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    if device == "cpu":
        tf.config.set_visible_devices([], "GPU")
        return tf, "cpu"
    if device == "gpu" and not gpus:
        raise SystemExit(
            "no GPU visible to TensorFlow; install the CUDA-enabled build or use --device cpu"
        )
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:  # pragma: no cover - already initialised
            pass
    return tf, ("gpu" if gpus else "cpu")


def _dataset(
    frame,
    images_root: Path | None,
    size: int,
    preprocessor: Preprocessor | None,
    batch_size: int,
    training: bool,
    seed: int,
):
    import tensorflow as tf

    from .images import load_from_manifest

    paths = frame["path"].astype(str).to_numpy()
    labels = frame["label"].map(LABEL_TO_INDEX).to_numpy(dtype=np.int32)

    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))

    def _load(raw_path):
        image = load_from_manifest(raw_path.decode("utf-8"), images_root, size=size)
        if preprocessor is not None:
            image = preprocessor.transform(image)
        return image.astype(np.float32)

    def _map(path, label):
        image = tf.numpy_function(_load, [path], tf.float32)
        image.set_shape([size, size, 3])
        if training:
            image = tf.image.random_flip_left_right(image, seed=seed)
            image = tf.image.random_flip_up_down(image, seed=seed)
            image = tf.image.rot90(
                image, k=tf.random.uniform([], 0, 4, dtype=tf.int32, seed=seed)
            )
            image = tf.image.random_brightness(image, max_delta=25.0, seed=seed)
        return image, label

    if training:
        dataset = dataset.shuffle(buffer_size=min(len(paths), 8192), seed=seed)
    dataset = dataset.map(_map, num_parallel_calls=tf.data.AUTOTUNE)
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def build_model(size: int, dropout: float, weights: str | None):
    """MobileNetV3-Small backbone with a small classification head."""
    from tensorflow import keras
    from tensorflow.keras import layers

    inputs = keras.Input(shape=(size, size, 3), name="image")
    backbone = keras.applications.MobileNetV3Small(
        input_shape=(size, size, 3),
        include_top=False,
        weights=weights,
        include_preprocessing=True,  # expects pixels in [0, 255]
    )
    backbone.trainable = False
    features = backbone(inputs, training=False)
    pooled = layers.GlobalAveragePooling2D()(features)
    pooled = layers.Dropout(dropout)(pooled)
    outputs = layers.Dense(len(LABELS), activation="softmax", name="class_probs")(pooled)
    return keras.Model(inputs, outputs, name="pathoshift_cnn"), backbone


def _loss_with_smoothing(keras, num_classes: int, label_smoothing: float = 0.0):
    """Sparse categorical cross-entropy that honours ``label_smoothing``.

    Keras 3 removed ``label_smoothing`` from ``SparseCategoricalCrossentropy``
    (it is only available on the dense ``CategoricalCrossentropy``). The model
    outputs softmax probabilities, so we one-hot the integer targets on the fly
    and delegate to ``categorical_crossentropy``, which still supports smoothing.
    """
    label_smoothing = float(label_smoothing)
    if not 0.0 <= label_smoothing < 1.0:
        raise ValueError(f"label_smoothing must be in [0, 1), got {label_smoothing}")

    def loss_fn(y_true, y_pred):
        indices = keras.ops.cast(keras.ops.reshape(y_true, (-1,)), "int32")
        targets = keras.ops.one_hot(indices, num_classes)
        return keras.losses.categorical_crossentropy(
            targets, y_pred, label_smoothing=label_smoothing
        )

    loss_fn.__name__ = "sparse_categorical_crossentropy"
    return loss_fn


class MacroF1Callback:
    """Recomputes validation macro F1 each epoch, for monitoring and checkpointing."""

    def __init__(self, validation_dataset, y_true: np.ndarray, batch_verbose: int = 0):
        from tensorflow import keras

        class _Callback(keras.callbacks.Callback):
            def __init__(self, outer):
                super().__init__()
                self.outer = outer
                self.best = 0.0

            def on_epoch_end(self, epoch, logs=None):
                logs = logs if logs is not None else {}
                probabilities = self.model.predict(
                    self.outer.validation_dataset, verbose=0
                )
                predicted = probabilities.argmax(axis=1)
                value = self.outer._score(predicted)
                self.best = max(self.best, value)
                logs["val_macro_f1"] = value
                print(f" — val_macro_f1: {value:.4f}")

        self._callback = _Callback(self)
        self.validation_dataset = validation_dataset
        self.y_true = y_true

    def _score(self, predicted: np.ndarray) -> float:
        from sklearn.metrics import f1_score

        return float(
            f1_score(
                self.y_true,
                predicted,
                labels=list(range(len(LABELS))),
                average="macro",
                zero_division=0,
            )
        )

    def as_keras(self):
        return self._callback


def train(
    config: Mapping[str, Any],
    manifest_path: str | Path,
    images_root: str | Path | None,
    output_dir: str | Path,
    epochs: int | None = None,
    batch_size: int | None = None,
    weights: str | None = None,
    device: str = "auto",
    limit: int = 0,
    validation_manifest: str | Path | None = None,
) -> TrainingResult:
    """Train the CNN and persist weights, preprocessing state and metadata."""
    tf, active_device = _configure_device(device)
    from tensorflow import keras

    settings = dict(config.get("cnn", {}) or {})
    seed = int(config.get("seed", 42))
    size = int(config.get("data", {}).get("image_size", 224))
    epochs = int(epochs or settings.get("epochs", 8))
    fine_tune_epochs = int(settings.get("fine_tune_epochs", 6))
    batch_size = int(batch_size or settings.get("batch_size", 32))
    weights = weights if weights is not None else settings.get("weights", "imagenet")
    weights = None if str(weights).lower() in {"none", "null", "scratch"} else str(weights)

    tf.keras.utils.set_random_seed(seed)

    root = Path(images_root) if images_root else None
    train_frame = read_manifest(manifest_path)
    if train_frame["label"].isna().any():
        raise SystemExit("training manifest must contain labels")
    if limit:
        per_class = max(1, limit // train_frame["label"].nunique())
        train_frame = train_frame.groupby("label", group_keys=False).head(per_class)
    if validation_manifest:
        val_frame = read_manifest(validation_manifest)
    else:
        raise SystemExit("--validation is required to select the best checkpoint")

    preprocessor = Preprocessor.from_config(config)
    if preprocessor.color == "reinhard":
        print("fitting Reinhard reference on the training split…")
        from .images import load_from_manifest

        sample = train_frame.sample(n=min(len(train_frame), 400), random_state=seed)
        preprocessor.fit(
            load_from_manifest(row.path, root, size=size)
            for row in sample.itertuples(index=False)
        )

    train_dataset = _dataset(
        train_frame, root, size, preprocessor, batch_size, training=True, seed=seed
    )
    val_dataset = _dataset(
        val_frame, root, size, preprocessor, batch_size, training=False, seed=seed
    )
    val_labels = val_frame["label"].map(LABEL_TO_INDEX).to_numpy(dtype=np.int32)

    model, backbone = build_model(size, float(settings.get("dropout", 0.3)), weights)
    loss = _loss_with_smoothing(
        keras, len(LABELS), float(settings.get("label_smoothing", 0.0))
    )

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    checkpoint_path = destination / "model.keras"
    f1_monitor = MacroF1Callback(val_dataset, val_labels)

    print(f"device={active_device} weights={weights} train={len(train_frame)} val={len(val_frame)}")

    started = time.perf_counter()
    model.compile(
        optimizer=keras.optimizers.Adam(float(settings.get("learning_rate", 1e-3))),
        loss=loss,
        metrics=["accuracy"],
    )
    history_stage1 = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=epochs,
        callbacks=[
            f1_monitor.as_keras(),
            keras.callbacks.ModelCheckpoint(
                str(checkpoint_path), monitor="val_macro_f1", mode="max",
                save_best_only=True, verbose=1,
            ),
            keras.callbacks.EarlyStopping(
                monitor="val_macro_f1", mode="max", patience=3, restore_best_weights=True
            ),
        ],
        verbose=2,
    )

    history: dict[str, list[float]] = {
        key: [float(value) for value in values]
        for key, values in history_stage1.history.items()
    }

    if fine_tune_epochs > 0:
        unfreeze_from = int(settings.get("unfreeze_from", 100))
        backbone.trainable = True
        for layer in backbone.layers[:unfreeze_from]:
            layer.trainable = False
        print(f"fine-tuning from layer {unfreeze_from} with lr={settings.get('fine_tune_learning_rate', 5e-5)}")
        model.compile(
            optimizer=keras.optimizers.Adam(
                float(settings.get("fine_tune_learning_rate", 5e-5))
            ),
            loss=loss,
            metrics=["accuracy"],
        )
        history_stage2 = model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=fine_tune_epochs,
            callbacks=[
                MacroF1Callback(val_dataset, val_labels).as_keras(),
                keras.callbacks.ModelCheckpoint(
                    str(checkpoint_path), monitor="val_macro_f1", mode="max",
                    save_best_only=True, verbose=1,
                ),
                keras.callbacks.EarlyStopping(
                    monitor="val_macro_f1", mode="max", patience=3, restore_best_weights=True
                ),
            ],
            verbose=2,
        )
        for key, values in history_stage2.history.items():
            history.setdefault(key, []).extend(float(value) for value in values)

    elapsed = time.perf_counter() - started

    best = keras.models.load_model(checkpoint_path)
    best.save(destination / "model.keras")

    metadata = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pathoshift_version": __version__,
        "tensorflow": tf.__version__,
        "device": active_device,
        "seed": seed,
        "labels": list(LABELS),
        "n_train": int(len(train_frame)),
        "n_validation": int(len(val_frame)),
        "image_size": size,
        "batch_size": batch_size,
        "weights": weights or "scratch",
        "preprocess": preprocessor.describe(),
        "config": dict(config),
        "history": history,
        "train_seconds": round(elapsed, 1),
        "best_val_macro_f1": max(history.get("val_macro_f1", [0.0])),
    }
    (destination / "meta.json").write_text(
        json.dumps(metadata, indent=2, default=str), encoding="utf-8"
    )
    print(f"saved {checkpoint_path}")
    return TrainingResult(
        output_dir=destination,
        history=history,
        best_val_macro_f1=metadata["best_val_macro_f1"],
        train_seconds=elapsed,
        device=active_device,
    )


def _load_bundle(model_dir: str | Path):
    from tensorflow import keras

    directory = Path(model_dir)
    weights = directory / "model.keras" if directory.is_dir() else directory
    if not weights.is_file():
        raise SystemExit(f"model not found: {weights}")
    meta_path = weights.parent / "meta.json"
    metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    model = keras.models.load_model(weights)
    preprocessor = metadata.get("preprocess") or {}
    restored = Preprocessor(
        color=preprocessor.get("color", "none"),
        denoise=preprocessor.get("denoise", "none"),
        denoise_kernel=int(preprocessor.get("denoise_kernel", 3)),
        clahe=bool(preprocessor.get("clahe", False)),
        clahe_clip=float(preprocessor.get("clahe_clip", 2.0)),
    )
    if restored.color == "reinhard":
        restored.mean = np.asarray(preprocessor.get("reference_mean"), dtype=np.float32)
        restored.std = np.asarray(preprocessor.get("reference_std"), dtype=np.float32)
    return model, restored, metadata


def predict(
    model_dir: str | Path,
    manifest_path: str | Path,
    images_root: str | Path | None,
    output: str | Path,
    batch_size: int = 32,
    device: str = "auto",
    robustness_path: str | Path | None = None,
    robustness_output: str | Path | None = None,
    save_perturbed: str | Path | None = None,
    limit: int = 0,
) -> list[Path]:
    """Predict a manifest (and optionally its robustness cases) as CSV."""
    from tensorflow import keras

    from . import perturbations
    from .images import load_from_manifest

    _tf, active_device = _configure_device(device)
    model, preprocessor, metadata = _load_bundle(model_dir)
    size = int(metadata.get("image_size", 224))
    root = Path(images_root) if images_root else None
    written: list[Path] = []

    def _predict_frame(frame, transform=None) -> np.ndarray:
        images = []
        for row in frame.itertuples(index=False):
            image = load_from_manifest(row.path, root, size=size)
            if transform is not None:
                image = transform(row, image)
            if preprocessor.enabled:
                image = preprocessor.transform(image)
            images.append(image.astype(np.float32))
        array = np.stack(images)
        return model.predict(array, batch_size=batch_size, verbose=2)

    frame = read_manifest(manifest_path)
    if limit:
        frame = frame.head(limit)
    started = time.perf_counter()
    probabilities = _predict_frame(frame)
    print(f"device={active_device} inference {time.perf_counter() - started:.1f}s for {len(frame)}")
    indices = probabilities.argmax(axis=1)
    rows = [
        {
            "image_id": str(image_id),
            "predicted_label": LABELS[index],
            "confidence": float(probabilities[position, index]),
        }
        for position, (image_id, index) in enumerate(zip(frame["image_id"], indices))
    ]
    written.append(
        write_predictions(
            pd.DataFrame(rows),
            output,
            ordered_ids=frame["image_id"].tolist(),
        )
    )

    if robustness_path and robustness_output:
        cases = read_robustness(robustness_path)
        known = set(frame["image_id"])
        cases = cases[cases["source_image_id"].isin(known)].reset_index(drop=True)
        if cases.empty:
            raise SystemExit("robustness cases do not match the manifest image ids")
        # ``read_robustness`` names the source tile column ``source_path``;
        # the shared loader expects ``path``.
        cases["path"] = cases["source_path"]
        saved = Path(save_perturbed) if save_perturbed else None

        def _apply(row, image):
            case = {
                "image_id": row.image_id,
                "kind": row.kind,
                "params": row.params,
                "seed": row.seed,
            }
            perturbed = perturbations.apply_case(image, case, global_seed=int(metadata.get("seed", 42)))
            if saved is not None:
                perturbations.write_perturbed_image(perturbed, saved / f"{row.image_id}.png")
            return perturbed

        robustness_started = time.perf_counter()
        probabilities = _predict_frame(cases, _apply)
        print(
            f"device={active_device} robustness inference "
            f"{time.perf_counter() - robustness_started:.1f}s for {len(cases)}"
        )
        indices = probabilities.argmax(axis=1)
        rows = [
            {
                "image_id": str(image_id),
                "predicted_label": LABELS[index],
                "confidence": float(probabilities[position, index]),
            }
            for position, (image_id, index) in enumerate(zip(cases["image_id"], indices))
        ]
        written.append(
            write_predictions(
                pd.DataFrame(rows),
                robustness_output,
                ordered_ids=cases["image_id"].tolist(),
            )
        )
    return written
