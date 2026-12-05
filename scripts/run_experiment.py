"""Run one experiment (one config) end to end, with results in its own folder.

    uv run python scripts/run_experiment.py --config configs/proposal.yaml --name proposal

By default only TRAIN and VALIDATION are used (safe for choosing/ablating).
Add --robustness to also run robustness.csv -- do that once per configuration,
after the set of configurations has been fixed, and never tune on its result.

Outputs go to outputs/<name>/ :
    model.joblib, model.json            trained model + training record
    predictions_validation.csv          validation predictions (submission contract)
    predictions_robustness.csv          only with --robustness
    metrics.json, confusion_*.png       local evaluator
    errors/                             error gallery
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from pathoshift.cli import main as cli


def run(step: str, argv: list[str]) -> None:
    print(f"\n=== {step} ===", flush=True)
    started = time.perf_counter()
    code = cli(argv)
    if code != 0:
        raise SystemExit(f"step '{step}' failed with exit code {code}")
    print(f"({step}: {time.perf_counter() - started:.1f}s)", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--name", required=True, help="folder name under outputs/")
    parser.add_argument("--data", default="data/raw", help="folder with the CSVs")
    parser.add_argument("--images-root", default="data/raw/images")
    parser.add_argument("--robustness", action="store_true", help="also run robustness.csv (once per config!)")
    parser.add_argument("--retrain", action="store_true", help="train even if the model already exists")
    args = parser.parse_args()

    data = Path(args.data)
    out = Path("outputs") / args.name
    out.mkdir(parents=True, exist_ok=True)
    model = out / "model.joblib"
    pred_val = out / "predictions_validation.csv"
    pred_rob = out / "predictions_robustness.csv"

    if args.retrain or not model.is_file():
        run("train", ["train", "--config", args.config, "--manifest", str(data / "train.csv"),
                      "--images-root", args.images_root, "--output", str(model)])
    else:
        print(f"model already trained: {model} (use --retrain to redo)")

    run("predict validation", ["predict", "--config", args.config, "--manifest", str(data / "validation.csv"),
                               "--images-root", args.images_root, "--model", str(model), "--output", str(pred_val)])

    evaluate = ["evaluate", "--manifest", str(data / "validation.csv"), "--predictions", str(pred_val),
                "--images-root", args.images_root, "--output", str(out / "metrics.json"),
                "--errors", str(out / "errors")]

    if args.robustness:
        run("robustness", ["robustness", "--config", args.config, "--manifest", str(data / "validation.csv"),
                           "--robustness", str(data / "robustness.csv"), "--images-root", args.images_root,
                           "--model", str(model), "--output", str(pred_rob)])
        evaluate += ["--robustness-predictions", str(pred_rob),
                     "--robustness-manifest", str(data / "robustness.csv")]

    run("evaluate", evaluate)
    print(f"\nPronto. Resultados em {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
