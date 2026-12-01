"""Controlled comparison: baseline versus the preprocessing proposal.

Runs the four configurations below under the same protocol (train.csv only,
validation.csv for comparison, robustness.csv for the final evaluation) and
writes a comparison table to ``outputs/ablation/``.

Usage:
    python scripts/run_ablation.py            # all variants
    python scripts/run_ablation.py --only proposal
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

VARIANTS: dict[str, str] = {
    "baseline": "configs/baseline.yaml",
    "proposal": "configs/proposal.yaml",
    "ablation_no_denoise": "configs/ablation_no_denoise.yaml",
    "ablation_no_normalization": "configs/ablation_no_normalization.yaml",
}

ROOT = Path(__file__).resolve().parents[1]
TRAIN = "data/raw/train.csv"
VALIDATION = "data/raw/validation.csv"
ROBUSTNESS = "data/raw/robustness.csv"
IMAGES = "data/images"


def run(command: list[str]) -> float:
    started = time.perf_counter()
    completed = subprocess.run(command, cwd=ROOT)
    if completed.returncode != 0:
        raise SystemExit(f"command failed: {' '.join(command)}")
    return time.perf_counter() - started


def _row(name: str, config: str, payload: dict, output: Path, timings: dict[str, float]) -> dict[str, object]:
    validation = payload["validation"]
    robustness = payload["robustness"]
    return {
        "variant": name,
        "config": config,
        "val_accuracy": validation["accuracy"],
        "val_macro_f1": validation["macro_f1"],
        "rob_accuracy": robustness["accuracy"],
        "rob_macro_f1": robustness["macro_f1"],
        "delta_macro_f1": robustness["macro_f1"] - validation["macro_f1"],
        "train_seconds": round(timings.get("train", 0.0), 1),
        "predict_seconds": round(timings.get("predict", 0.0), 1),
        "robustness_seconds": round(timings.get("robustness", 0.0), 1),
        "by_kind": {
            kind: round(values["macro_f1"], 4)
            for kind, values in payload.get("robustness_by_kind", {}).items()
        },
    }


def _stored_timings(output: Path) -> dict[str, float]:
    record = output / "model.json"
    if not record.is_file():
        return {}
    try:
        return {"train": float(json.loads(record.read_text(encoding="utf-8")).get("train_seconds", 0.0))}
    except (json.JSONDecodeError, TypeError, ValueError):
        return {}


def variant(name: str, config: str, output_root: Path, force: bool = False) -> dict[str, object]:
    output = output_root / name
    output.mkdir(parents=True, exist_ok=True)
    metrics_path = output / "metrics.json"
    model = output / "model.joblib"

    reuse_training = metrics_path.is_file() and model.is_file() and not force
    if reuse_training:
        print(f"\n=== {name}: reusing trained model, re-measuring inference ===")
        train_seconds = float(_stored_timings(output).get("train", 0.0))
    else:
        print(f"\n=== {name} ({config}) ===")
        train_seconds = run(
            [sys.executable, "-m", "pathoshift", "train", "--config", config,
             "--manifest", TRAIN, "--images-root", IMAGES, "--output", str(model)]
        )

    predict_seconds = run(
        [sys.executable, "-m", "pathoshift", "predict", "--config", config,
         "--manifest", VALIDATION, "--images-root", IMAGES, "--model", str(model),
         "--output", str(output / "predictions_validation.csv")]
    )
    robustness_seconds = run(
        [sys.executable, "-m", "pathoshift", "robustness", "--config", config,
         "--manifest", VALIDATION, "--robustness", ROBUSTNESS, "--images-root", IMAGES,
         "--model", str(model), "--output", str(output / "predictions_robustness.csv")]
    )
    run(
        [sys.executable, "-m", "pathoshift", "evaluate", "--manifest", VALIDATION,
         "--predictions", str(output / "predictions_validation.csv"),
         "--robustness-manifest", ROBUSTNESS,
         "--robustness-predictions", str(output / "predictions_robustness.csv"),
         "--images-root", IMAGES, "--output", str(metrics_path),
         "--errors", str(output / "errors")]
    )

    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    return _row(
        name,
        config,
        payload,
        output,
        {"train": train_seconds, "predict": predict_seconds, "robustness": robustness_seconds},
    )


def write_report(rows: list[dict[str, object]], output_root: Path) -> None:
    headers = [
        ("variant", "variant"),
        ("val_macro_f1", "val F1-macro"),
        ("rob_macro_f1", "rob F1-macro"),
        ("delta_macro_f1", "delta"),
        ("val_accuracy", "val acc"),
        ("rob_accuracy", "rob acc"),
        ("train_seconds", "train s"),
        ("predict_seconds", "infer s"),
    ]
    lines = [
        "| " + " | ".join(title for _, title in headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in rows:
        cells = []
        for key, _ in headers:
            value = row[key]
            if isinstance(value, float):
                cells.append(f"{value:.4f}" if abs(value) < 10 else f"{value:.1f}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")

    kinds = sorted({kind for row in rows for kind in row["by_kind"]})
    if kinds:
        lines.append("")
        lines.append("| variant | " + " | ".join(kinds) + " |")
        lines.append("|" + "|".join("---" for _ in range(len(kinds) + 1)) + "|")
        for row in rows:
            values = [f"{row['by_kind'].get(kind, float('nan')):.4f}" for kind in kinds]
            lines.append(f"| {row['variant']} | " + " | ".join(values) + " |")

    text = "\n".join(lines) + "\n"
    (output_root / "comparison.md").write_text(text, encoding="utf-8")
    import csv

    with (output_root / "comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("\n" + text)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", default=None, help="run a single variant name")
    parser.add_argument("--output", default="outputs/ablation")
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--force", action="store_true", help="re-run variants that already have metrics")
    args = parser.parse_args()

    output_root = Path(args.output)
    if args.clean:
        shutil.rmtree(output_root, ignore_errors=True)
    output_root.mkdir(parents=True, exist_ok=True)

    selected = (
        {args.only: VARIANTS[args.only]} if args.only else VARIANTS
    )
    rows = []
    for name, config in selected.items():
        rows.append(variant(name, config, output_root, force=args.force))

    ordered = [row for name in VARIANTS for row in rows if row["variant"] == name]
    write_report(ordered or rows, output_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
