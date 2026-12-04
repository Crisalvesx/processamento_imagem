Work on digital pathology. The objective is to investigate, in a reproducible manner, how choices regarding preprocessing, representation, classification, aggregation, and validation affect the robustness of the system.

- classification
- clustering

As a starting point, cluster by colors and then apply a CNN

### 2. Initial glossary

|Term|Brief description|
|---|---|
|**Baseline**|Simple and reproducible implementation used as a point of comparison.|
|**Calibration**|Correspondence between the confidence stated by the model and how often it is correct.|
|**Domain**|Data acquisition context, such as laboratory, scanner, or staining protocol.|
|**H&E**|Hematoxylin and eosin staining, common in histopathological images.|
|**Digital slide / WSI**|Digital image of an entire slide (_Whole Slide Image_), potentially gigapixels in size.|
|**Domain shift**|Change in the image distribution between training and use, caused by origin, staining, or acquisition.|
|**Patch / tile**|Smaller crop extracted from an image or slide, processable individually.|
|**Patient/slide split**|Separation that prevents images from the same patient or slide from appearing in both training and testing.|
|**External validation**|Evaluation on data collected from a different source than the one used for training.|

### 3. Learning objectives

- Apply image processing operations to a real problem, justifying the choices made.
- Analyze color, illumination, texture, noise, resolution, focus, and acquisition artifacts.
- Build and compare [image classification](https://www.dcc.ufrrj.br/moodle/mod/resource/view.php?id=17638 "Classificação de Imagens") baselines.
- Organize experiments with proper separation between development and evaluation.
- Measure predictive quality, uncertainty, computational cost, and robustness.
- Communicate limitations, biases, and risks of a computer vision application in healthcare.

## 4. Environment

- **Python 3.13** is required. TensorFlow publishes no wheels for 3.14+, so the
  project is pinned in `.python-version` and `requires-python`.
- Dependencies: `requirements.txt` (or `uv sync`, which reads `pyproject.toml`).

```bash
uv sync --python 3.13          # creates .venv and installs everything
uv run pytest -q               # smoke tests (synthetic tiles, no dataset needed)
```

## 5. Running the pipeline

All commands read the official manifests (`train.csv`, `validation.csv`,
`robustness.csv`, `labels.csv`) and the image folder distributed by the
discipline. Seed and configuration live in `configs/baseline.yaml`.

```bash
# 1. check environment, versions and config
uv run pathoshift describe

# 2. validate manifests and write normalised copies
uv run pathoshift prepare \
  --train data/train.csv --validation data/validation.csv \
  --robustness data/robustness.csv --labels data/labels.csv \
  --images-root data/images --output outputs/manifests

# 3. exploratory analysis: classes, dimensions, color, focus, background
uv run pathoshift inspect \
  --manifest data/validation.csv --images-root data/images --output outputs/eda

# 4. train the classical baseline (colour/HSV descriptors + linear model)
uv run pathoshift train \
  --manifest data/train.csv --images-root data/images --output outputs/baseline.joblib

# 5. predict validation (writes the submission contract)
uv run pathoshift predict \
  --manifest data/validation.csv --images-root data/images \
  --model outputs/baseline.joblib --output predictions_validation.csv

# 6. robustness: applies robustness.csv perturbations, then predicts
uv run pathoshift robustness \
  --manifest data/validation.csv --robustness data/robustness.csv \
  --images-root data/images --model outputs/baseline.joblib \
  --output predictions_robustness.csv

# 7. local evaluator: F1-macro, per-class F1, confusion matrix, error gallery
uv run pathoshift evaluate \
  --manifest data/validation.csv --predictions predictions_validation.csv \
  --robustness-predictions predictions_robustness.csv \
  --images-root data/images --output outputs/metrics.json
```

`predict`/`robustness` always write exactly `image_id,predicted_label,confidence`
with `confidence` in `[0, 1]`, and refuse to write when ids, labels or the
confidence range break the contract.

### Proposal: colour normalisation + denoising

Motivation comes from the baseline failure modes below: Gaussian noise destroys
the HSV descriptors, and brightness/contrast shift moves every histogram bin.
`src/pathoshift/preprocess.py` implements a composable stage:

| Option | Effect | Targets |
|---|---|---|
| `color: reinhard` | maps each tile to the CIELAB statistics of the training split (fitted on `train.csv` only) | brightness/contrast, scanner colour drift |
| `denoise: median\|gaussian` | 3×3 smoothing before featurisation | additive noise |
| `clahe: true` | local contrast equalisation on L | uneven illumination |

Configurations: `configs/baseline.yaml` (none), `configs/proposal.yaml`
(Reinhard + median), `configs/ablation_no_denoise.yaml` (Reinhard only) and
`configs/ablation_no_normalization.yaml` (median only). The ablation is
reproduced end to end with:

```bash
uv run python scripts/run_ablation.py --clean
```

### CNN in TensorFlow (GPU, optional)

`pathoshift cnn-train` trains a MobileNetV3-Small (ImageNet weights) with a
two-stage schedule: frozen backbone, then fine-tuning of the last blocks. The
validation macro F1 drives checkpoint selection. Weights, preprocessing state and
metadata are stored together, so inference is self-contained and offline.

```bash
# training (run on a GPU machine; --device cpu also works, just slower)
uv run pathoshift cnn-train --config configs/cnn.yaml \
  --manifest data/raw/train.csv --validation data/raw/validation.csv \
  --images-root data/images --output outputs/cnn --device gpu

# prediction for both submission files
uv run pathoshift cnn-predict --model outputs/cnn \
  --manifest data/raw/validation.csv --images-root data/images \
  --robustness data/raw/robustness.csv \
  --output predictions_validation.csv \
  --robustness-output predictions_robustness.csv

# same evaluation protocol as the baseline
uv run pathoshift evaluate --manifest data/raw/validation.csv \
  --predictions predictions_validation.csv \
  --robustness-manifest data/raw/robustness.csv \
  --robustness-predictions predictions_robustness.csv \
  --images-root data/images --output outputs/metrics_cnn.json
```

Declared external assets: MobileNetV3-Small pre-trained on ImageNet (Keras
application, downloaded once and stored locally). Use `--weights none` to train
from scratch if the discipline's final policy forbids pre-trained weights.

### Research question

Does stain/colour normalisation before the classifier reduce the macro-F1 drop
under the colour/brightness perturbation of `robustness.csv`?

### Results

Protocol: train on `train.csv` (9,000), compare on `validation.csv` (2,250),
final evaluation on `robustness.csv` (2,250 cases). Seed 42, `logreg` on the
same descriptors in all variants.

**Baseline**

| Split | Accuracy | Macro F1 |
|---|---|---|
| validation | 0.8524 | 0.8528 |
| robustness | 0.5280 | 0.5340 |

Δ macro F1 = **−0.3187**

**Controlled comparison and ablation** (`scripts/run_ablation.py`)

| Variant | val F1-macro | rob F1-macro | Δ | val acc | rob acc | train s | infer s |
|---|---|---|---|---|---|---|---|
| baseline (no preprocessing) | 0.8528 | 0.5340 | −0.3187 | 0.8524 | 0.5280 | 185 | 32 |
| **proposal** (Reinhard + median) | 0.8133 | **0.6182** | **−0.1951** | 0.8133 | 0.6187 | 357 | 88 |
| ablation: Reinhard only | 0.8035 | 0.5608 | −0.2427 | 0.8040 | 0.5604 | 374 | 76 |
| ablation: median only | 0.8503 | 0.5838 | −0.2665 | 0.8498 | 0.5916 | 77 | 26 |

**Robustness macro F1 per perturbation**

| Variant | blur | color (bright./contrast) | jpeg | noise |
|---|---|---|---|---|
| baseline | 0.4026 | 0.4468 | **0.7793** | 0.3000 |
| proposal | **0.7100** | 0.5092 | 0.6393 | 0.5592 |
| ablation: Reinhard only | 0.6050 | **0.5353** | 0.6388 | 0.3794 |
| ablation: median only | 0.5251 | 0.4136 | 0.7198 | **0.5870** |

Reading of the results:

* The proposal raises robustness macro F1 by **+0.084 absolute (+15.8% relative)**
  and cuts the validation→robustness drop from **−0.319 to −0.195**.
* The gain is **not free**: validation macro F1 falls 0.040 (0.8528 → 0.8133).
  The median filter removes high-frequency detail that separates STR/DEB in
  clean tiles.
* **Denoising drives the noise/blur gains** (noise 0.300 → 0.559, blur 0.403 →
  0.710). Normalisation alone barely moves noise (0.379).
* **Reinhard is what protects colour/brightness**: median alone *hurts* it
  (0.4468 → 0.4136), while Reinhard + median recovers to 0.5092 and Reinhard
  alone reaches the best value (0.5353).
* **JPEG is the honest loser**: 0.779 → 0.639. Median filtering removes exactly
  the high-frequency content that survives compression; this must be reported
  as a limitation, not hidden.
* Worst classes remain STR, DEB and MUC in both settings — the same confusion,
  so the proposal improves robustness broadly rather than patching one class.

Cost: proposal inference is 88 s (validation) + 83 s (robustness) on CPU, well
inside the 10-minute-per-manifest budget.

Perturbation semantics: `color` is the official `brightness_contrast` case
(`brightness=0.15;contrast=1.20`), applied as
`out = (x − 0.5)·contrast + 0.5 + brightness` on the [0, 1] range; the per-case
`seed` from `robustness.csv` is used directly for the Gaussian noise.

### Status

- [x] Manifest ingestion, validation and the submission contract
- [x] Deterministic perturbations (brightness/contrast, JPEG, blur, noise)
- [x] Local evaluator (accuracy, macro F1, per-class F1, confusion matrix, per-perturbation breakdown)
- [x] Classical baseline (HSV histograms + channel statistics + linear model)
- [x] Colour/stain normalisation proposal (Reinhard + median denoising)
- [x] Controlled comparison and ablation
- [x] Lightweight CNN in TensorFlow (script ready; training to be run on GPU)
- [ ] Report (6 pages) and presentation
