"""End-to-end smoke tests with synthetic tiles.

These do not replace experiments on the official dataset: they only guarantee
that the manifest contract, the perturbations and the metric computation behave
as specified, so the pipeline can be trusted the day the real package arrives.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pathoshift import LABELS, metrics, perturbations
from pathoshift.cli import main
from pathoshift.manifests import ManifestError, read_manifest, read_robustness

CLASSES = ["ADI", "NORM", "TUM"]


def _make_tiles(root: Path, per_class: int = 6, size: int = 32) -> Path:
    rng = np.random.default_rng(0)
    for index, label in enumerate(CLASSES):
        folder = root / "images" / label
        folder.mkdir(parents=True, exist_ok=True)
        for number in range(per_class):
            base = np.full((size, size, 3), 40 + index * 60, dtype=np.uint8)
            noise = rng.integers(0, 25, size=(size, size, 3), dtype=np.uint8)
            image = np.clip(base.astype(int) + noise, 0, 255).astype(np.uint8)
            from PIL import Image

            Image.fromarray(image).save(folder / f"{label}_{number:03d}.tif")
    return root / "images"


def _manifest(root: Path, name: str, per_class: int = 6) -> Path:
    rows = []
    for label in CLASSES:
        for number in range(per_class):
            rows.append(
                {
                    "image_id": f"{label}_{number:03d}",
                    "path": f"{label}/{label}_{number:03d}.tif",
                    "label": label,
                }
            )
    path = root / name
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


@pytest.fixture()
def dataset(tmp_path: Path) -> dict[str, Path]:
    root = tmp_path
    images_root = _make_tiles(root)
    return {
        "root": root,
        "images": images_root,
        "train": _manifest(root, "train.csv"),
        "validation": _manifest(root, "validation.csv", per_class=3),
    }


def test_read_manifest_contract(dataset):
    frame = read_manifest(dataset["train"])
    assert list(frame.columns) == ["image_id", "path", "label"]
    assert set(frame["label"]).issubset(set(LABELS))


def test_read_manifest_rejects_unknown_label(tmp_path: Path):
    path = tmp_path / "bad.csv"
    pd.DataFrame([{"image_id": "a", "path": "a.tif", "label": "XYZ"}]).to_csv(path, index=False)
    with pytest.raises(ManifestError):
        read_manifest(path)


def test_perturbations_are_deterministic_and_bounded():
    image = np.full((16, 16, 3), 128, dtype=np.uint8)
    case = {"image_id": "A_1", "kind": "noise", "params": {"sigma": 0.1}, "seed": 7}
    first = perturbations.apply_case(image, case, global_seed=42)
    second = perturbations.apply_case(image, case, global_seed=42)
    np.testing.assert_array_equal(first, second)
    assert first.dtype == np.uint8
    assert first.shape == image.shape


def test_perturbation_aliases_and_errors():
    image = np.full((8, 8, 3), 100, dtype=np.uint8)
    darkened = perturbations.apply_perturbation(image, "brightness", {"factor": 0.5})
    assert darkened.mean() < image.mean()
    with pytest.raises(ValueError):
        perturbations.normalise_kind("sepia")


def test_read_robustness_normalises_params(tmp_path: Path):
    path = tmp_path / "robustness.csv"
    pd.DataFrame(
        [
            {"image_id": "TUM_1", "perturbation": "JPEG Compression", "quality": 30, "seed": 11},
            {"image_id": "ADI_1", "perturbation": "gaussian blur", "sigma": 1.5, "seed": 12},
        ]
    ).to_csv(path, index=False)
    frame = read_robustness(path)
    assert frame["kind"].tolist() == ["jpeg", "blur"]
    assert frame.loc[0, "params"]["quality"] == 30
    assert frame.loc[1, "seed"] == 12


def test_metrics_match_manual_computation():
    y_true = ["TUM", "TUM", "ADI", "NORM"]
    y_pred = ["TUM", "ADI", "ADI", "ADI"]
    result = metrics.classification_metrics(y_true, y_pred, [0.9, 0.6, 0.7, 0.5])
    assert result["accuracy"] == pytest.approx(0.5)
    # ADI: precision 1/3, recall 1.0 -> F1 0.5; TUM: precision 1.0, recall 0.5
    assert result["per_class"]["ADI"]["f1"] == pytest.approx(0.5, rel=1e-6)
    assert result["per_class"]["TUM"]["recall"] == pytest.approx(0.5)
    assert result["macro_f1"] == pytest.approx((0.5 + 0.0 + 2 / 3) / 3, rel=1e-6)
    assert result["confusion_matrix_labels"] == ["ADI", "NORM", "TUM"]
    assert result["mean_confidence"] == pytest.approx(0.675)


def test_pipeline_end_to_end(dataset, tmp_path: Path):
    root = dataset["root"]
    outputs = tmp_path / "outputs"
    images_root = str(dataset["images"])

    assert main(["prepare", "--train", str(dataset["train"]), "--validation",
                 str(dataset["validation"]), "--images-root", images_root,
                 "--output", str(outputs / "manifests")]) == 0

    model = outputs / "baseline.joblib"
    assert main(["train", "--manifest", str(dataset["train"]), "--images-root", images_root,
                 "--output", str(model)]) == 0
    assert model.is_file()

    predictions = outputs / "predictions_validation.csv"
    assert main(["predict", "--manifest", str(dataset["validation"]),
                 "--images-root", images_root, "--model", str(model),
                 "--output", str(predictions)]) == 0

    frame = pd.read_csv(predictions)
    assert list(frame.columns) == ["image_id", "predicted_label", "confidence"]
    assert frame["confidence"].between(0, 1).all()

    metrics_path = outputs / "metrics.json"
    assert main(["evaluate", "--manifest", str(dataset["validation"]),
                 "--predictions", str(predictions), "--output", str(metrics_path)]) == 0
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert "macro_f1" in payload["validation"]
    assert (outputs / "confusion_validation.png").is_file()


def test_read_robustness_official_format(tmp_path: Path):
    path = tmp_path / "robustness.csv"
    pd.DataFrame(
        [
            {"image_id": "robust_ADI_A1", "source_image_id": "ADI_A1",
             "source_image_path": "ADI/A1.tif", "label": "ADI",
             "perturbation": "brightness_contrast",
             "parameters": "brightness=0.15;contrast=1.20", "seed": 20261113},
            {"image_id": "robust_TUM_T1", "source_image_id": "TUM_T1",
             "source_image_path": "TUM/T1.tif", "label": "TUM",
             "perturbation": "gaussian_noise", "parameters": "stddev=12", "seed": 20261114},
        ]
    ).to_csv(path, index=False)
    frame = read_robustness(path)
    assert frame["kind"].tolist() == ["color", "noise"]
    assert frame["image_id"].tolist() == ["robust_ADI_A1", "robust_TUM_T1"]
    assert frame["source_image_id"].tolist() == ["ADI_A1", "TUM_T1"]
    assert frame.loc[0, "params"] == {"brightness": 0.15, "contrast": 1.2}
    assert frame.loc[1, "params"] == {"stddev": 12}


def test_brightness_contrast_official_params():
    image = np.full((8, 8, 3), 100, dtype=np.uint8)
    out = perturbations.apply_perturbation(image, "brightness_contrast",
                                           {"brightness": 0.15, "contrast": 1.2})
    expected = np.clip((100 / 255 - 0.5) * 1.2 + 0.5 + 0.15, 0, 1) * 255
    assert abs(float(out.mean()) - expected) <= 1.0  # brighter, not near-black


def test_robustness_command_uses_source_ids(dataset, tmp_path: Path):
    outputs = tmp_path / "outputs"
    images_root = str(dataset["images"])
    model = outputs / "baseline.joblib"
    assert main(["train", "--manifest", str(dataset["train"]), "--images-root", images_root,
                 "--output", str(model)]) == 0

    kinds = [("brightness_contrast", "brightness=0.15;contrast=1.20"), ("jpeg", "quality=35"),
             ("gaussian_blur", "sigma=1.2"), ("gaussian_noise", "stddev=12")]
    validation = pd.read_csv(dataset["validation"])
    rows = []
    for index, record in validation.iterrows():
        kind, parameters = kinds[index % 4]
        rows.append({"image_id": f"robust_{record['image_id']}", "source_image_id": record["image_id"],
                     "source_image_path": record["path"], "label": record["label"],
                     "perturbation": kind, "parameters": parameters, "seed": 1000 + index})
    robustness = tmp_path / "robustness.csv"
    pd.DataFrame(rows).to_csv(robustness, index=False)

    output = outputs / "predictions_robustness.csv"
    assert main(["robustness", "--manifest", str(dataset["validation"]), "--robustness",
                 str(robustness), "--images-root", images_root, "--model", str(model),
                 "--output", str(output)]) == 0
    frame = pd.read_csv(output)
    assert frame["image_id"].tolist() == [f"robust_{i}" for i in validation["image_id"]]
    assert frame["confidence"].between(0, 1).all()


def _write_config(path: Path, color: str, denoise: str) -> Path:
    path.write_text(
        "seed: 42\n"
        "data:\n  image_size: 32\n"
        f"preprocess:\n  color: {color}\n  denoise: {denoise}\n  denoise_kernel: 3\n  clahe: false\n"
        "features:\n  hist_bins: 8\n  include_quality: true\n"
        "model:\n  kind: logreg\n  C: 1.0\n  max_iter: 500\n",
        encoding="utf-8",
    )
    return path


def test_preprocessing_is_fitted_stored_and_reused(dataset, tmp_path: Path):
    config = _write_config(tmp_path / "proposal.yaml", "reinhard", "median")
    images_root = str(dataset["images"])
    model_path = tmp_path / "out" / "model.joblib"
    assert main(["train", "--config", str(config), "--manifest", str(dataset["train"]),
                 "--images-root", images_root, "--output", str(model_path)]) == 0

    from pathoshift.baseline import BaselineModel
    model = BaselineModel.load(model_path)
    assert model.preprocessor is not None and model.preprocessor.enabled
    assert model.preprocessor.mean is not None  # reference fitted on training tiles
    assert model.features["preprocess"]["color"] == "reinhard"

    predictions = tmp_path / "out" / "predictions_validation.csv"
    assert main(["predict", "--config", str(config), "--manifest", str(dataset["validation"]),
                 "--images-root", images_root, "--model", str(model_path),
                 "--output", str(predictions)]) == 0
    assert len(pd.read_csv(predictions)) == 9


def test_no_preprocessing_keeps_baseline_unchanged(dataset, tmp_path: Path):
    config = _write_config(tmp_path / "baseline.yaml", "none", "none")
    model_path = tmp_path / "base" / "model.joblib"
    assert main(["train", "--config", str(config), "--manifest", str(dataset["train"]),
                 "--images-root", str(dataset["images"]), "--output", str(model_path)]) == 0
    from pathoshift.baseline import BaselineModel
    assert BaselineModel.load(model_path).preprocessor is None


def test_robustness_applies_preprocessing_after_perturbation(dataset, tmp_path: Path):
    config = _write_config(tmp_path / "proposal.yaml", "reinhard", "median")
    images_root = str(dataset["images"])
    model_path = tmp_path / "out" / "model.joblib"
    main(["train", "--config", str(config), "--manifest", str(dataset["train"]),
          "--images-root", images_root, "--output", str(model_path)])
    validation = pd.read_csv(dataset["validation"])
    kinds = ["brightness_contrast", "jpeg", "gaussian_blur", "gaussian_noise"]
    params = ["brightness=0.15;contrast=1.20", "quality=35", "sigma=1.2", "stddev=12"]
    rows = [{"image_id": f"robust_{r.image_id}", "source_image_id": r.image_id,
             "source_image_path": r.path, "label": r.label, "perturbation": kinds[i % 4],
             "parameters": params[i % 4], "seed": 500 + i} for i, r in enumerate(validation.itertuples())]
    robustness = tmp_path / "robustness.csv"
    pd.DataFrame(rows).to_csv(robustness, index=False)
    output = tmp_path / "out" / "predictions_robustness.csv"
    assert main(["robustness", "--config", str(config), "--manifest", str(dataset["validation"]),
                 "--robustness", str(robustness), "--images-root", images_root,
                 "--model", str(model_path), "--output", str(output)]) == 0
    val_pred = tmp_path / "out" / "predictions_validation.csv"
    main(["predict", "--config", str(config), "--manifest", str(dataset["validation"]),
          "--images-root", images_root, "--model", str(model_path), "--output", str(val_pred)])
    metrics_path = tmp_path / "out" / "metrics.json"
    assert main(["evaluate", "--manifest", str(dataset["validation"]), "--predictions", str(val_pred),
                 "--robustness-predictions", str(output), "--robustness-manifest", str(robustness),
                 "--no-errors", "--output", str(metrics_path)]) == 0
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert set(payload["robustness_by_perturbation"]) == {"color", "jpeg", "blur", "noise"}
