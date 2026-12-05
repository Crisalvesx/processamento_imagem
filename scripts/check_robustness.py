"""Sanity check of the robustness experiment (no training, no tuning).

1. Contract/coverage: predictions_robustness.csv covers exactly the ids of
   robustness.csv, with valid labels and confidences.
2. Macro F1 per perturbation type (the report needs this breakdown).
3. Effect check: re-applies the perturbations to a few source images and prints
   how much each one changed the image, and saves original-vs-perturbed
   examples so the result can be inspected visually.

Run from the project root:
    uv run python scripts/check_robustness.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from pathoshift import LABELS, images, manifests, perturbations


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--robustness", default="data/raw/robustness.csv")
    parser.add_argument("--predictions", default="outputs/predictions_robustness.csv")
    parser.add_argument("--images-root", default="data/raw/images")
    parser.add_argument("--output", default="outputs/robustness_check.png")
    parser.add_argument("--sample", type=int, default=20, help="images per perturbation for the effect check")
    args = parser.parse_args()

    cases = manifests.read_robustness(args.robustness)
    predictions = pd.read_csv(args.predictions, dtype={"image_id": str})
    problems = 0

    def check(name: str, condition: bool, detail: str = "") -> None:
        nonlocal problems
        print(f"[{'OK' if condition else 'FALHOU'}] {name} {detail}")
        problems += 0 if condition else 1

    print("== 1. Contrato e cobertura ==")
    check("linhas no robustness.csv == linhas nas predições",
          len(cases) == len(predictions), f"({len(cases)} vs {len(predictions)})")
    check("image_id sem duplicatas", not predictions["image_id"].duplicated().any())
    check("mesmo conjunto de image_id (robust_...)",
          set(cases["image_id"]) == set(predictions["image_id"]))
    check("todos os rótulos previstos são das 9 classes",
          set(predictions["predicted_label"]).issubset(set(LABELS)))
    check("confiança entre 0 e 1", bool(predictions["confidence"].between(0, 1).all()))

    merged = cases.merge(predictions, on="image_id", how="left")
    if merged["predicted_label"].isna().any():
        print("   há imagens sem predição; interrompendo.")
        return 1

    print("\n== 2. F1-macro por tipo de perturbação ==")
    rows = []
    for kind, group in merged.groupby("kind"):
        rows.append({
            "perturbação": kind,
            "n": len(group),
            "acurácia": float((group["label"] == group["predicted_label"]).mean()),
            "F1-macro": float(f1_score(group["label"], group["predicted_label"],
                                       labels=list(LABELS), average="macro", zero_division=0)),
        })
    print(pd.DataFrame(rows).round(4).to_string(index=False))

    print("\n== 3. Efeito de cada perturbação (amostra) ==")
    root = Path(args.images_root)
    source = pd.read_csv(args.robustness)[["image_id", "source_image_path"]]
    cases = cases.merge(source, on="image_id")
    gallery = []
    for kind, group in cases.groupby("kind"):
        diffs, focus_ratio, brightness = [], [], []
        for position, row in enumerate(group.head(args.sample).itertuples(index=False)):
            path = manifests.resolve_path(row.source_image_path, root)
            original = images.load_rgb(path, size=224)
            case = {"image_id": row.image_id, "kind": row.kind, "params": row.params, "seed": row.seed}
            perturbed = perturbations.apply_case(original, case)
            delta = perturbed.astype(float) - original.astype(float)
            diffs.append(np.abs(delta).mean())
            brightness.append(delta.mean())
            focus_ratio.append(images.focus_score(perturbed) / max(images.focus_score(original), 1e-9))
            if position == 0:
                gallery.append((f"orig {row.label}", original))
                gallery.append((f"{kind} {row.params}", perturbed))
        print(f"{kind:>6} | params={group.iloc[0]['params']} | mudança média por pixel={np.mean(diffs):6.2f}"
              f" | variação de brilho={np.mean(brightness):+6.2f} | nitidez depois/antes={np.mean(focus_ratio):6.2f}")

    destination = images.save_contact_sheet(gallery, args.output, columns=4)
    print(f"\nExemplos original x perturbada salvos em: {destination}")
    print("\nResultado:", "tudo certo" if problems == 0 else f"{problems} verificação(ões) falharam")
    return 0 if problems == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())